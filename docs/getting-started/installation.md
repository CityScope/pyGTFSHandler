# Installation

Python 3.11 or newer.

```bash
pip install "pygtfshandler @ git+https://github.com/CityScope/pyGTFSHandler.git"
```

## Extras

| Extra | For |
|---|---|
| `plot` | plots and maps |
| `osm` | OpenStreetMap extracts |
| `geocoding` | geocoding |
| `gpu` | CUDA GPU (CuPy); the CPU is used without it |

```bash
pip install "pygtfshandler[plot] @ git+https://github.com/CityScope/pyGTFSHandler.git"
```

## From a clone

```bash
git clone https://github.com/CityScope/pyGTFSHandler.git
cd pyGTFSHandler
pip install -e .
```
