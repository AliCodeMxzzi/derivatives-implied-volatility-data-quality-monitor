# Scheduling the daily run

The entry point is one command:

```
python -m ivmon.pipeline                 # pull a new snapshot, process it, report, alert (dry run)
python -m ivmon.pipeline --skip-ingest   # re-process the latest stored snapshot
python -m ivmon.pipeline --send-alerts   # also post alerts to Slack (needs SLACK_WEBHOOK_URL)
```

Exit code is 0 when every step succeeded and 1 if any step failed, so any
scheduler can treat a failed run as a failure.

Pull during US market hours (about 6:30am to 1:00pm Pacific). Outside them
Yahoo returns 0/0 quotes and the `zero_bid_rate` alert fires.

## Option 1: cron on an always-on Linux machine (durable history)

```
# 11:00 Pacific on weekdays (machine timezone = America/Los_Angeles)
0 11 * * 1-5  cd /path/to/repo && .venv/bin/python -m ivmon.pipeline --send-alerts >> data/pipeline.log 2>&1
```

## Option 2: Windows Task Scheduler (this project's dev machine)

```
schtasks /Create /TN "IVMonitor" /SC WEEKLY /D MON,TUE,WED,THU,FRI /ST 11:00 ^
  /TR "\"C:\path\to\repo\.venv\Scripts\python.exe\" -m ivmon.pipeline" ^
  /SD 01/01/2027
```
(Run it with the repo as the working directory, e.g. by wrapping it in a .bat file.)
The machine must be on at that time.

## Option 3: GitHub Actions (`.github/workflows/daily.yml`)

Tries every two hours on weekdays. `ivmon.market_hours` lets a scheduled run
continue only if the US market is open (New York time, regular NYSE holidays and
early closes) and today has no complete snapshot yet. A run that continues
uploads the report as an artifact, and posts to Slack if the
`SLACK_WEBHOOK_URL` repository secret exists. You can also start
it by hand with "Run workflow", which skips the market-hours check.

Limitation: runners are wiped after every run, so the workflow keeps the DuckDB
file in the Actions cache. Caches can be evicted, so history is best-effort.
GitHub scheduled runs can also start hours late: when the workflow was scheduled
once a day, only 3 of 32 runs (November 10 to December 24, 2026) began during US
market hours. Several tries a day make a market-hours snapshot likely, not
certain. Use option 1 or 2 when the time of the snapshot matters.

## Cron vs Airflow, and why not Airflow here

| | cron / Task Scheduler / Actions | Airflow |
|---|---|---|
| Setup | one line / one file | scheduler, web server, metadata DB, workers |
| Retries, backfills, dependency graph, UI | none built in (we handle step failure inside the pipeline) | built in |
| Fits when | one job, one machine, a daily cadence | dozens of interdependent jobs, several teams, backfills |

This project is one daily job with eight sequential steps, and the step
dependency handling already lives in `pipeline.py`. Airflow would add more
operational surface (a service to run, monitor and upgrade) than the pipeline
itself. If the number of jobs or data sources grew, or we needed backfills with
per-task retries and a UI, that is the point to move to Airflow (or Dagster/Prefect).
