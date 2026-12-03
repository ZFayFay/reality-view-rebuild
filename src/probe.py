"""Print the schema, row count and a sample of small values for every table of the probe segment."""
from pathlib import Path
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
for f in sorted((ROOT / "data" / "probe").glob("*/*.parquet")):
    pf = pq.ParquetFile(f)
    print(f"\n##### {f.parent.name}  rows={pf.metadata.num_rows}  MB={f.stat().st_size / 1e6:.1f}")
    row = pf.read_row_group(0).slice(0, 1).to_pylist()[0]
    for field in pf.schema_arrow:
        v = row[field.name]
        if isinstance(v, (bytes, bytearray)):
            s = f"<{len(v)} bytes>"
        elif isinstance(v, list):
            s = f"<list len {len(v)}> {v[:6]}"
        else:
            s = repr(v)
        print(f"{field.name} | {field.type} | {s[:160]}")
