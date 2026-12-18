"""FastMCP server: SMILES ↔ InChI ↔ InChIKey (stdio). Used by practice/A02.ipynb."""

from __future__ import annotations

from fastmcp import FastMCP
from rdkit import Chem

mcp = FastMCP("inchi-demo")


@mcp.tool
def smiles_to_inchi(smiles: str) -> str:
    """SMILES → InChI."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"bad SMILES: {smiles!r}")
    return Chem.MolToInchi(mol)


@mcp.tool
def inchi_to_inchikey(inchi: str) -> str:
    """InChI → InChIKey."""
    if not inchi.startswith("InChI="):
        raise ValueError(f"expected InChI, got {inchi!r}")
    return Chem.InchiToInchiKey(inchi)


if __name__ == "__main__":
    mcp.run()
