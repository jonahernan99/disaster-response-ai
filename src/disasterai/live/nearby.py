"""Which live alerts are near a Colombian municipality, and what happened there before.

For each alert the nearest DIVIPOLA municipality centre is found with PostGIS's KNN
operator ``<->`` (served by the GiST index on ``admin2.centre``, nearest first, no full
sort), kept if it lies within ``km``, and joined to the number of past UNGRD events of the
same hazard in that municipality: a first piece of context for a response team.

Distances are to municipality centres: DIVIPOLA has no boundaries, so an alert inside a
large municipality can be farther from its centre than from a neighbour's.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import psycopg

NEAR_COLOMBIA = """
select a.source, a.source_id, a.hazard, a.title, a.event_time, a.alert_level,
       m.admin2_code, m.name as municipality, d.name as department,
       round((st_distance(a.geom, m.centre) / 1000)::numeric, 1) as km,
       (select count(*) from event e
        where e.country_code = 'CO' and e.admin2_code = m.admin2_code
          and e.hazard = a.hazard) as past_events
from live_alert a
cross join lateral (
    select admin2_code, admin1_code, name, centre from admin2
    where country_code = 'CO' and centre is not null
    order by centre <-> a.geom
    limit 1
) m
join admin1 d on d.country_code = 'CO' and d.admin1_code = m.admin1_code
where st_dwithin(a.geom, m.centre, %(metres)s)
  and a.event_time >= now() - make_interval(days => %(days)s)
order by a.event_time desc
"""


def near_colombia(conn: psycopg.Connection, km: float = 100, days: int = 30) -> list[dict]:
    """Alerts of the last ``days`` days within ``km`` of a Colombian municipality centre."""
    from psycopg.rows import dict_row

    with conn.cursor(row_factory=dict_row) as cur:
        return cur.execute(NEAR_COLOMBIA, {"metres": km * 1000, "days": days}).fetchall()
