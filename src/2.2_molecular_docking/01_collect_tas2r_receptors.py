
from pathlib import Path
import requests
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "receptors"
OUT.mkdir(parents=True, exist_ok=True)

GENES = [
    "TAS2R1", "TAS2R3", "TAS2R4", "TAS2R5",
    "TAS2R7", "TAS2R8", "TAS2R9", "TAS2R10",
    "TAS2R13", "TAS2R14", "TAS2R16",
    "TAS2R19", "TAS2R20", "TAS2R30",
    "TAS2R31", "TAS2R38", "TAS2R39",
    "TAS2R40", "TAS2R41", "TAS2R42",
    "TAS2R43", "TAS2R45", "TAS2R46",
    "TAS2R50", "TAS2R60"
]

session = requests.Session()
rows = []

for gene in GENES:
    url = "https://rest.uniprot.org/uniprotkb/search"
    params = {
        "query": f"(gene_exact:{gene}) AND (organism_id:9606) AND (reviewed:true)",
        "format": "json",
        "size": 20
    }
    response = session.get(url, params=params, timeout=45)
    response.raise_for_status()
    records = response.json()["results"]

    matches = []
    for record in records:
        names = record.get("genes", [])
        primary_names = [
            x.get("geneName", {}).get("value")
            for x in names
        ]
        if gene in primary_names:
            matches.append(record)

    if len(matches) != 1:
        raise RuntimeError(
            f"{gene}: expected one reviewed match, found {len(matches)}"
        )

    record = matches[0]
    accession = record["primaryAccession"]
    sequence = record["sequence"]["value"]

    fasta = OUT / f"{gene}.fasta"
    fasta.write_text(
        f">{gene}|{accession}|Homo_sapiens\n{sequence}\n"
    )

    af_url = (
        f"https://alphafold.ebi.ac.uk/files/"
        f"AF-{accession}-F1-model_v4.pdb"
    )

    rows.append({
        "receptor": gene,
        "uniprot": accession,
        "length": len(sequence),
        "fasta_file": str(fasta.relative_to(ROOT)),
        "alphafold_candidate_url": af_url,
        "experimental_pdb_candidate": {
            "TAS2R14": "8RQL",
            "TAS2R16": "9K6L",
            "TAS2R46": "7XP6"
        }.get(gene, ""),
        "structure_status": "not_yet_validated"
    })

df = pd.DataFrame(rows)
path = OUT / "tas2r_receptor_master.csv"
df.to_csv(path, index=False)

print(df[[
    "receptor", "uniprot", "length",
    "experimental_pdb_candidate"
]].to_string(index=False))
print(f"\nSaved: {path}")
