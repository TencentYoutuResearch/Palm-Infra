"""Generate independent local NVMe references. No route data is used to populate the server."""
import csv
import os
import re
import subprocess
import sys
from pathlib import Path

out = Path(sys.argv[2]).resolve()
out.mkdir(parents=True, exist_ok=True)
repo = Path(__file__).resolve().parents[2]
package = Path(sys.argv[1]).resolve()
prompts = ["What is 37 plus 58? Give the sum.", "写一句描写冬日清晨的中文短句。"]
with (out/"local-references.csv").open("w") as f:
    w = csv.writer(f)
    w.writerow(["device", "prompt", "tokens", "direct_bytes"])
    for device in ["cpu", "cuda"]:
        for i, prompt in enumerate(prompts):
            log = out/f"local-{device}-{i}.log"
            with log.open("w") as fp:
                subprocess.run([repo/"build_cuda/mollm_bench",
                                "--device",device,"--package",package,"--prompt",prompt,"--expert-cache-mb","4096",
                                "--threads","8","--expert-io-workers","1","--warmup","0","--repeat","1",
                                "--temperature","0","--max-new-tokens","8","--n-ctx","32768",
                                "--no-expert-cross-layer-prefetch","--print-token-ids"],stdout=fp,stderr=subprocess.STDOUT,
                               env={**os.environ,"MOLLM_SSD_DIRECT_IO":"1"},check=True)
            data = log.read_text()
            ids = re.search(r"^generated_token_ids=(.*)$",data,re.M)[1]
            read = int(re.search(r"^transport_decode_direct_file_bytes=(\d+)",data,re.M)[1])
            assert read > 0 and "transport_decode_buffered_file_bytes=0" in data
            w.writerow([device,prompt,ids,read]); f.flush()
            print(device,i,ids,read,flush=True)
