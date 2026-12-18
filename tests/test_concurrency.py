"""Transactions and concurrency control, shown on the live-alert store.

Needs DISASTERAI_TEST_DSN; skipped otherwise. Each writer is its own connection, so these are
real concurrent transactions, not simulations.
"""

import random
import threading
from collections import defaultdict

import pytest
from test_live_ingest import quake

from disasterai.live.ingest import ingest


def run_in_threads(*targets):
    errors = []

    def wrap(target):
        try:
            target()
        except Exception as error:  # collected and checked by the test
            errors.append(error)

    threads = [threading.Thread(target=wrap, args=(t,)) for t in targets]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=60)
    assert not any(t.is_alive() for t in threads), "a writer is still blocked"
    return errors


def test_locking_rows_in_opposite_orders_deadlocks(live_pg, pg_connect):
    """The problem the ingest avoids: two transactions, two rows, opposite orders."""
    import psycopg

    ingest(live_pg, "usgs", [quake("us1"), quake("us2")])
    barrier = threading.Barrier(2, timeout=30)

    def writer(first, second):
        def run():
            with pg_connect() as conn, conn.transaction():
                conn.execute("set local lock_timeout = '20s'")
                update = "update live_alert set title = title where source_id = %s"
                conn.execute(update, (first,))
                barrier.wait()  # both now hold their first row
                conn.execute(update, (second,))

        return run

    errors = run_in_threads(writer("us1", "us2"), writer("us2", "us1"))
    assert len(errors) == 1
    assert isinstance(errors[0], psycopg.errors.DeadlockDetected)


def test_parallel_ingests_never_deadlock_and_the_newest_version_wins(live_pg, pg_connect):
    """Eight writers send overlapping batches in shuffled orders, five rounds each."""
    keys = [f"us{i:02d}" for i in range(40)]
    sent = defaultdict(set)
    lock = threading.Lock()

    def writer(seed):
        def run():
            rng = random.Random(seed)
            with pg_connect() as conn:
                for _ in range(5):
                    batch = [quake(key, minutes=rng.randrange(60)) for key in keys]
                    rng.shuffle(batch)
                    with lock:
                        for alert in batch:
                            sent[alert.source_id].add(alert.modified)
                    ingest(conn, "usgs", batch)

        return run

    errors = run_in_threads(*(writer(seed) for seed in range(8)))
    assert errors == []

    final = dict(live_pg.execute("select source_id, modified from live_alert").fetchall())
    assert final == {key: max(versions) for key, versions in sent.items()}
    # The trigger kept exactly one old version per replacement.
    mismatched = live_pg.execute(
        "select count(*) from live_alert a where revisions - 1 <> "
        "(select count(*) from live_alert_version v where v.source_id = a.source_id)"
    ).fetchone()[0]
    assert mismatched == 0
    runs = live_pg.execute("select count(*), sum(inserted) from ingest_run").fetchone()
    assert runs == (40, len(keys))  # every key inserted exactly once across all writers


@pytest.fixture
def tally(live_pg, pg_connect):
    with live_pg.transaction():
        live_pg.execute("create table tally (id integer primary key, n integer not null)")
        live_pg.execute("insert into tally values (1, 0)")
    return pg_connect(), pg_connect()


def test_read_committed_loses_an_update(tally, live_pg):
    """Both read n, then each writes back n + 1: the classic read-modify-write race."""
    a, b = tally
    with b.transaction():
        with a.transaction():
            n_a = a.execute("select n from tally where id = 1").fetchone()[0]
            n_b = b.execute("select n from tally where id = 1").fetchone()[0]
            a.execute("update tally set n = %s where id = 1", (n_a + 1,))
        # a has committed n = 1; b still believes n = 0 and writes 1 again.
        b.execute("update tally set n = %s where id = 1", (n_b + 1,))
    assert live_pg.execute("select n from tally").fetchone() == (1,)  # one increment lost


def test_repeatable_read_refuses_the_lost_update(tally, live_pg):
    import psycopg

    a, b = tally
    b.isolation_level = psycopg.IsolationLevel.REPEATABLE_READ
    with pytest.raises(psycopg.errors.SerializationFailure), b.transaction():
        with a.transaction():
            n_a = a.execute("select n from tally where id = 1").fetchone()[0]
            n_b = b.execute("select n from tally where id = 1").fetchone()[0]
            a.execute("update tally set n = %s where id = 1", (n_a + 1,))
        b.execute("update tally set n = %s where id = 1", (n_b + 1,))
    # b was rolled back; the application must retry its whole transaction.
    assert live_pg.execute("select n from tally").fetchone() == (1,)


def test_an_atomic_update_needs_no_retry(tally, live_pg):
    """What the ingest does: the new value is computed inside the UPDATE itself."""
    a, b = tally
    with b.transaction():
        with a.transaction():
            a.execute("update tally set n = n + 1 where id = 1")
        b.execute("update tally set n = n + 1 where id = 1")
    assert live_pg.execute("select n from tally").fetchone() == (2,)
