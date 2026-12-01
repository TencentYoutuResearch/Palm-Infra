"""Validate both devices and two unrelated prompts using the full remote replica."""
import csv
import os
import re
import subprocess
import sys
from pathlib import Path

out = Path(sys.argv[4]).resolve()
launcher = Path(__file__).with_name("run.py")
work, package = map(Path, sys.argv[1:3])
remote_package = sys.argv[3]
with (out/"local-references.csv").open() as f:
    refs = list(csv.DictReader(f))
with (out/"validation.csv").open("w") as f:
    writer = csv.writer(f)
    writer.writerow(["device","prompt","tokens","decode_rdma_reads","decode_rdma_bytes","prefill_rdma_reads"])
    for device in ["cpu","cuda"]:
        cases = [row for row in refs if row["device"] == device]
        for attempt in range(1,4):
            path = out/f"remote-{device}-{attempt}.log"
            with path.open("w") as log:
                proc = subprocess.run([sys.executable,launcher,work,package,remote_package,device,
                                       *(row["prompt"] for row in cases)],stdout=log,stderr=subprocess.STDOUT,
                                      env={**os.environ,"MOLLM_CHECK_EXPERT_EDGES":"1"})
            data = path.read_text()
            if proc.returncode == 0:
                break
            if not any(msg in data.lower() for msg in ("retry counter exceeded", "link probe")) or attempt == 3:
                sys.exit(f"full expert run failed, see {path}")
        ids = re.findall(r"^tokens=(.*)$",data,re.M)
        stats = re.findall(r"^result,(.*)$",data,re.M)
        assert len(ids) == len(cases) == len(stats)
        assert "expert_regions=48 experts=24576 payload_bytes=68325212160" in data
        assert "checked_region_edges=96" in data and "registrations=1 deregistrations=1" in data
        for case, tokens, stat in zip(cases,ids,stats):
            tokens = tokens.rstrip(",")
            device_result,mode,tps,ms,reads,n,pool,prefill = stat.split(",")
            assert device_result == device and tokens == case["tokens"] and int(n) == int(reads)*2780160 > 0 and int(prefill) > 0
            writer.writerow([device,case["prompt"],tokens,reads,n,prefill])
            f.flush()
            print(device,case["prompt"],reads,n,flush=True)
