"""Test of the batch executor with fake tasks (no CadQuery needed)."""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.batch_executor import BatchExecutor

if __name__ == "__main__":
    items = ([{"op": "echo", "value": i} for i in range(6)]
             + [{"op": "sleep"}, {"op": "crash"}, {"op": "raise"}, {"op": "exit"}]
             + [{"op": "echo", "value": 100 + i} for i in range(6)])
    start = time.time()
    pool = BatchExecutor("fake_tasks:run", workers=2, timeout_s=2, recycle_after=4)
    results = pool.map(items)
    pool.close()
    elapsed = time.time() - start

    assert [r for r in results[:6]] == [("ok", i * 2) for i in range(6)]
    assert results[6][0] == "timeout", results[6]
    assert results[7][0] in ("crash", "error"), results[7]          # a dead worker is detected
    assert results[8] == ("error", "ValueError: boom"), results[8]
    assert results[9][0] == "error" and "SystemExit" in results[9][1], results[9]
    assert results[10:] == [("ok", (100 + i) * 2) for i in range(6)], "workers must recover after failures"
    print(f"All batch-executor tests passed ({elapsed:.1f} s). Statuses:",
          [r[0] for r in results])
