"""Price the selected placements as soon as the verified singleton routes are collected."""
import fcntl
import json
from pathlib import Path
import sys
from study import CAPTURE, main
from slot_budget import main as slot_budget
from service_limits import measure

HERE=Path(__file__).resolve().parent

if __name__=='__main__':
    with (HERE/'reconcile.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:sys.exit(0)
        source=CAPTURE/'route-bounds.json'; output=HERE/'live-results.json'
        if source.is_file() and not output.exists():
            result=main(True)
            previous=json.loads(source.read_bytes());assert result['checkpoint']==previous['checkpoint']
            for case,row in result['cases'].items():
                assert row['layouts']['stock']['future_aware_warm_mean_bytes']==previous['cases'][case]['future_aware_warm_mean_bytes']
                assert row['measured_late_bytes']==previous['cases'][case]['measured_mean_bytes']
            pending=output.with_suffix('.pending');pending.write_text(json.dumps(result,indent=2)+'\n');pending.replace(output)
        budget=HERE/'slot-budget-live.json'
        if output.is_file() and not budget.exists():
            result=slot_budget(True)
            pending=budget.with_suffix('.pending');pending.write_text(json.dumps(result,indent=2)+'\n');pending.replace(budget)
        limits=HERE/'service-limits-live.json'
        if output.is_file() and not limits.exists():
            result=measure(output)
            pending=limits.with_suffix('.pending');pending.write_text(json.dumps(result,indent=2)+'\n');pending.replace(limits)
