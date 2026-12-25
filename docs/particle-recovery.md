# Resume a long particle comparison

Use a trusted local [particle queue](training-lab.md#inspect-and-sequence-the-long-fits),
the ML extra and a signed-in Colab CLI. The campaign changes how updates are
dispatched. The fit, scoring contract and checkpoint format stay the same.
Inspect the queue first. These commands allocate nothing.

```sh
DATA=examples/generated/particle-10k-01
QUEUE=examples/generated/particle-colab-1224
JOURNAL="$QUEUE/smooth-auto-1225.jsonl"
colab usage
colab sessions
python -m benchmarks.particle_campaign "$DATA" "$QUEUE" --order 2 1
```

The next command **spends Colab units**. It selects fixed then annealed smooth
hybrids. It permits six T4 reservations in total, each with a 55-minute
command window, and at most 200,000 issued updates. With 5,000 updates saved
on job 2, the two fits need 195,000 more. The remaining allowance covers up
to five lost chunks. Completed jobs are skipped. Scoring is local.

```sh
python -u -m benchmarks.particle_campaign "$DATA" "$QUEUE" --order 2 1 \
  --execute --sessions 6 --steps 200000 --session-seconds 3300 \
  --reserve 10 --journal "$JOURNAL"
```

At 1.32 units per hour the six windows would cost about 7.26 units.
Rates can change and teardown takes extra time. The reserve is a minimum
balance at each start. It does not cap the final bill. The command never
purchases units. It requires an idle account at startup and verifies it again
after stopping each named runtime.

## What recovery guarantees

- Save locally every 1,000 updates via atomic replacement. Verify the input
  and worker contract, optimizer and random state, runtime, update count and
  recorded history before advancing. Only training inputs go to the runtime.
- Retry transfers on recognized transient failures. On an ambiguous execution,
  try to recover the exact next checkpoint once. Count the issued steps even
  when the last chunk was lost. Stop the session before rotating. Never repeat
  a training command on a runtime where its outcome is unknown.
- Start a fresh session from the last verified local checkpoint on a recognized
  disconnect or approaching deadline, while budget remains. Stop on unexpected
  errors, bad state, unverifiable allocation or failed release. Check the
  journal and `colab sessions` before intervening. Stop only the named runtime
  owned by this invocation with `colab stop -s NAME`.
- Keep the host process alive. After a host crash, first reconcile outstanding
  assignments and issued budget. A new execution needs a fresh journal and
  explicit remaining limits. There is no unbounded restart or reboot service.

## Inspect progress

```sh
python -m benchmarks.particle_campaign "$DATA" "$QUEUE" --order 2 1 --journal "$JOURNAL"
```

The journal separates issued steps from saved steps. Throughput includes
execution, transfer and verification of saved chunks. GPU percentage is the
sample-weighted device utilization during worker invocations. Peak used MiB is
sampled device memory. Missing samples remain unknown. Observed units are the
account balance change across each released session, subject to rounding and
delayed billing. Only scored jobs have an evaluation result.

These smooth controls keep the original experiment intact. To test transfer
to rapidly changing application currents, compare the rough jobs separately
at length scale 0.1, following [Brendel et al., §3.3 and Appendix B](https://doi.org/10.1007/s13218-026-00943-x).
A score on smooth inputs alone does not establish application accuracy.
