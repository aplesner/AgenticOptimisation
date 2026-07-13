# AgenticOptimisation

Small agentic benchmarks where an agent must optimise a real piece of
numerical code under token/time budgets, and a separate verifier scores the
result on speed, memory, and statistical correctness.

Current benchmark: make scipy's von Mises–Fisher sampler
(`vonmises_fisher_gen.rvs` in `original/multivariate.py`) as fast as possible
for dimensions up to 2048. See [benchmark/README.md](benchmark/README.md) for
the full design and how to run it; results land in
[benchmark/LEADERBOARD.html](benchmark/LEADERBOARD.html).

Quick start:

```sh
podman machine set --memory 10240 --cpus 6 && podman machine start
export ANTHROPIC_API_KEY=sk-ant-...
./benchmark/harness/run.sh my-run opus
```
