# script -> ipynb, cells split on "# %%"
from pathlib import Path
import nbformat as nbf

here = Path(__file__).resolve().parent
src = (here / "imu_noise_analysis.py").read_text(encoding="utf-8")
cells = []
for block in src.split("# %%")[1:]:
    if block.startswith(" [markdown]"):
        body = block[len(" [markdown]"):].strip("\n")
        text = "\n".join(line[2:] if line.startswith("# ") else line.lstrip("#") for line in body.splitlines())
        cells.append(nbf.v4.new_markdown_cell(text))
    else:
        cells.append(nbf.v4.new_code_cell(block.strip("\n")))
nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
nbf.write(nb, here / "IMU_noise_analysis.ipynb")
print(len(cells), "cells")
