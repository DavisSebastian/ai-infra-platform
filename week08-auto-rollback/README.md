# Week 8: a canary that rolls itself back

Week 6 made switching models instant and safe. Week 7 made it possible to tell when the new model is worse. This week closes the loop: a **canary controller**, a separate process, watches green's live traffic, and on an alert it sets green to 0% on its own. On a clean verdict it can also promote green step by step, 10% &rarr; 25% &rarr; 50% &rarr; 100%. No human needs to be watching a dashboard.

Write-up with diagrams: [docs/week08.html](https://davissebastian.github.io/ai-infra-platform/week08.html).

## Result: both directions, on the real model

Qwen2.5-0.5B (the Week 2 server, on an M-series Mac) behind the gateway, steady open-loop traffic at 2 requests/s, controller checking every 10 s. Blue serves card v1 in both runs.

| Run | Green serves | What the controller did | Time | Users who saw green | Failed requests |
|---|---|---|---|---|---|
| **Bad deploy** | card v3, the Week 7 silent failure ("Reply in at most five words.") | `alert` at 10% &rarr; green to 0% | **3 min 21 s** after the deploy | **50** | **0 of 841** |
| **Good deploy** | card v1 | 10 &rarr; 25 &rarr; 50 &rarr; 100% (`--promote`) | **6 min 25 s** to 100% | all, by the end | **0 of 1201** |

Card v3 scored 100% on the Week 5 eval, so the release gate let it through. Nothing errored. Drift on answer length, against both blue and the baseline, was what caught it.

Raw data: [results/](results/). For each run there's the controller's log, one line per check (`*-controller.jsonl`), every user request and whether it completed (`*-traffic.jsonl`), and for the bad deploy a summary built from the gateway's own request log ([bad-deploy-summary.json](results/bad-deploy-summary.json)). After the rollback, 432 more requests came in and green served none of them.

### What the numbers say

**The detection time is arithmetic, not statistics.** `decide()` won't judge fewer than 50 green records. At 2 req/s with green getting about 12% of traffic, 50 records take 50 / (2 &times; 0.124) &asymp; 202 s, and the real run took 200 s. The very first check that had 50 records raised the alert. The change was big enough that the statistics weren't the bottleneck: Week 7's detection curve showed 20 records would have done.

**So the number of users a bad canary reaches is about the minimum sample size, whatever the split.** At 10% the 50 green requests take 3+ minutes. At 25% they'd take about a minute and a half. Either way, about 50 users see the bad version, plus whatever arrives between two checks. The traffic split decides how *fast* you find out, and `MIN_RECORDS` decides how *many* users pay for it. Lowering `MIN_RECORDS` lowers the cost of a bad deploy but raises the false-alarm rate, which is the tradeoff Week 7 calibrated.

**Promotion speeds up at every step**, for the same reason. 10&rarr;25 took 3 min 31 s, 25&rarr;50 took 1 min 52 s, and 50&rarr;100 took 1 min 2 s: each step sends green more traffic, so it collects its 50 records sooner. Each step is judged only on traffic since the split last changed (see below), so the timer resets at every step.

**Zero failures, as Week 6 promised.** A rollback is the same atomic `POST /admin/traffic` as a manual switch. Requests already streaming from green finish, and new ones go to blue.

## How it works

```
every 10 s, one tick:
  GET /health                     which card each side serves, green's %, and when the split last changed
  Redis stream (Week 7)           green's records for its CURRENT card since that change; blue's over the same period
  compare() + decide() (Week 7)   green vs the baseline, and green vs blue   ->  ok / shift / warn / alert
  next_action() (policy.py)       hold / set traffic / done
  POST /admin/traffic (Week 6)    the atomic switch; on a rollback, also tag the version in MLflow
```

### The rules ([scripts/policy.py](scripts/policy.py))

A pure function, `next_action(green, verdict, rolled_back, promote)`. It does no network calls and reads no clock, so every rule has its own unit test.

| Situation | Action | Why |
|---|---|---|
| `alert`, at any step | green &rarr; 0% | Moving traffic **to** blue needs no proof: blue is the known-good version |
| `ok` or `shift`, promotion on | next step up (10, 25, 50, 100) | Moving traffic **to** green needs evidence, and this is it. `shift` means green matches blue, so the users changed, not green |
| `ok` or `shift`, promotion off | hold | |
| `warn`, `insufficient_data`, or no verdict | hold | Never act on missing or ambiguous evidence. Warnings are for a human |
| already rolled back | done, forever | No flapping: a rollback is final for that deployment, and a human redeploys |
| at 100% | done (unless `alert`) | Blue gets no traffic, so there's no control group left to compare with |
| unknown verdict, e.g. a typo `"alret"` | `ValueError` | A typo must not quietly turn into "hold" and so never roll back |

### The controller ([scripts/controller.py](scripts/controller.py))

| Design choice | What it means here |
|---|---|
| **Separate process** (control plane vs data plane) | The gateway stays fast and needs no torch. If the controller dies, the gateway keeps serving with the current split ("fail static") |
| **Level-triggered, stateless** | Each tick decides from the current state of the world, like a Kubernetes controller's reconcile loop. "This version was already rolled back" is a tag on the version in MLflow (`auto_rolled_back_at`), so a restarted controller neither forgets a rollback nor repeats it |
| **Judges green's current card only** | Records from before a deploy describe a different version |
| **Judges each step on its own traffic** | The gateway's `/health` now reports `traffic_since`, when the split last changed. Without it, the 50 records collected at 10% would instantly "prove" 25%, and the canary would race to 100% in three ticks |
| **Blue over the same period only** | The control group has to see the same users at the same time |
| **Can't read it, won't act** | An unreachable gateway or Redis gives verdict `None`, which means hold |
| **An audit trail** | A rollback tags the version (`auto_rolled_back_at`, `auto_rollback_reason`) and logs an MLflow run in the `canary-controller` experiment with the full verdict |

The controller takes every dependency (read the gateway, read records, judge, set traffic, the registry) as a function argument. The tests swap in fakes, so all 14 controller tests run without a network, Redis or a model. That's dependency injection, the same idea as constructor injection in Spring, without the container.

## Things that bit, and what they taught

- **Load made both sides "drift", and that blocked every promotion.** The baseline was captured one request at a time. At 2 req/s the model server queues, so TTFT rose on blue *and* green. Week 7's `decide()` called that a `warn`, and a warn holds, so no canary could ever be promoted. The fix was a new verdict, `shift`: green differs from the baseline, but blue shows the same difference, so green is as good as blue. Week 7's scenario B (users asking coding questions) is now a `shift` too. Monitoring asks "is the world different from last week?". A canary asks "is green as good as blue *right now*?". They're different questions.
- **The same data reads differently without the control group.** At the 50% step, the first check had 58 green records but only 42 blue ones, below the 50 needed to compare against blue. Judged against the baseline alone, TTFT looked like a `warn`. Eleven seconds later blue had 52 records, the comparison with blue was possible, and the verdict became `shift` &rarr; promote.
- **Stuck at 100% forever.** In the good run, once green had 100% of traffic, blue got none, so there was no control group left. Every check after that saw only the load-driven TTFT change against the baseline and said `warn: holding at 100%`. It logged that for four minutes until the run ended ([good-deploy-controller.jsonl](results/good-deploy-controller.jsonl)). The rule "at 100%, the canary analysis is over" came out of this, with a test that names the run. An `alert` at 100% still rolls back, because blue is still running.
- **Without `traffic_since`, every step after the first is free.** A 150-record window spans earlier steps. Judging 25% on records from 10% means promoting on evidence about a different traffic level. So the gateway records when the split changed, and the controller reads only what came after.

## Run it

From the repo root, with the MLflow stack, Redis and the Week 2 model server running (setup in the [Week 5](../week05-mlflow-registry/README.md) and [Week 2](../week02-thin-slice/README.md) READMEs), and cards v1 and v3 registered:

```bash
uv sync --group dev --group week02 --group week03-serve --group week05-registry --group week07

# blue on v1, green on the bad card v3, green at 0% to start
uv run python week05-mlflow-registry/scripts/release.py deploy 1 --to blue
uv run python week05-mlflow-registry/scripts/release.py deploy 3 --to green
UPSTREAM_URL=http://localhost:8000 GREEN_URL=http://localhost:8000 TRAFFIC_GREEN=0 \
  MLFLOW_TRACKING_URI=http://localhost:5001 ADMIN_TOKEN=dev-token RATE_LIMIT_ENABLED=0 \
  DRIFT_LOG=1 DRIFT_STREAM=week08:bad-deploy \
  uv run uvicorn gateway.main:app --port 8080

# terminal 2: steady users
uv run python week08-auto-rollback/scripts/traffic.py --rate 2 --duration 420 --out week08-auto-rollback/results/my-traffic.jsonl

# terminal 3: the deploy, then the controller
curl -s -X POST -H "X-Admin-Token: dev-token" -H 'Content-Type: application/json' \
  -d '{"green": 10}' localhost:8080/admin/traffic
DRIFT_STREAM=week08:bad-deploy MLFLOW_TRACKING_URI=http://localhost:5001 \
  uv run python week08-auto-rollback/scripts/controller.py --interval 10 --stop-when-done \
  --events week08-auto-rollback/results/my-controller.jsonl

# afterwards: what it cost, from the gateway's own log
uv run python week08-auto-rollback/scripts/summarize.py --stream week08:bad-deploy \
  --traffic week08-auto-rollback/results/my-traffic.jsonl --deploy-at <UTC time of the curl>
```

For the good deploy, put green on v1 instead and add `--promote` to the controller.

| Controller option | Default | Meaning |
|---|---|---|
| `--interval` | `10` | seconds between checks |
| `--promote` | off | on `ok`/`shift`, step green up 10 &rarr; 25 &rarr; 50 &rarr; 100 |
| `--window` | `150` | newest records per side to judge |
| `--min-records` | `50` | below this, `insufficient_data` (Week 7's `MIN_RECORDS`) |
| `--mlflow` | `$MLFLOW_TRACKING_URI` | unset: remember rollbacks in memory only (lost on restart) |
| `--embeddings` | `minilm` | `hashing` is the CI stand-in, with no model download |
| `--stop-when-done` | off | exit after a rollback or a full promotion |
| `--events` | unset | append every tick here as JSON lines |

Tests: `uv run pytest week08-auto-rollback/tests` (45: 31 for the rules, 14 for the controller with every dependency faked).

## CI/CD

The `test-week08` job in [ci.yml](../.github/workflows/ci.yml) runs the 45 unit tests, then [scripts/ci_safety_net.py](scripts/ci_safety_net.py), an end-to-end rollback on every push. It starts two fake model servers (blue answers in 20 words, green in 3), the real gateway with a Redis service container, and open-loop traffic. Then it deploys green at 50% and runs the real controller with the stand-in embedding. The job fails unless:

- the controller rolls green back **on its own**, within 25 s
- **not one** request fails, before, during or after
- afterwards the gateway sends green 0%, and the request log shows no new green requests

A rollback path that never runs is one that fails the day it's needed. This is the same idea as testing your backups by restoring them. The whole job needs no torch and takes under a minute.

## Limits

- **Promotion stops at traffic.** At 100% the controller is done, but recording green as the registry's `champion` is still a manual `release.py promote`.
- **One rollback is final.** Redeploying the same version needs a human to clear the `auto_rolled_back_at` tag. That's deliberate, to avoid flapping, but it is manual.
- **Drift is not quality** (Week 7's limit still holds). The controller rolls back on "different from blue in two ways", which caught v3. A model that is subtly worse while still looking the same would pass.
- **Small and slow by design here.** 2 req/s on a laptop makes each step take minutes. With production traffic the same 50 records arrive in seconds, and a larger `MIN_RECORDS` becomes affordable.

Next, Month 3: inference engines. Profiling where GPU memory goes, then vLLM and Triton.
