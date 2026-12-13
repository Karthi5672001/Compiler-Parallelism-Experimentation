# Automated demo (A1) — leased execution with no programmer input

`auto_demo.cpp` is an ordinary kernel plus an ordinary call site:
no runtime API calls, no annotations, no pragmas.

```bash
# Plain build: driver emits the contract, loop runs as written.
bash scripts/semantic-leases-clang.sh --semantic-leases-link-runtime \
    --semantic-leases-out=auto_contract.json \
    -I semantic-leases-v5_16/include -O2 -o auto_demo \
    demo/automated/auto_demo.cpp
./auto_demo        # results identical: yes

# Automated build: pass inserts a preheader dispatch; the runtime
# executes the region through the leased pipeline (embedded SEML
# contract), falling back to the original loop on any failure.
bash scripts/semantic-leases-clang.sh --semantic-leases-link-runtime \
    --semantic-leases-automate --semantic-leases-out=auto_contract.json \
    -I semantic-leases-v5_16/include -O2 -o auto_demo \
    demo/automated/auto_demo.cpp
./auto_demo        # results identical: yes
SL_PROFILE=1 ./auto_demo   # stderr shows leased modes taken
```

Set `SEMANTIC_LEASES_DISABLE=1` on the automated binary to force
the original loop path at runtime.

Design and eligibility rules: `docs/plans/AUTOMATION.md` (A1).
