# Módulos e Pacotes
`import modulo` carrega um módulo; `from modulo import nome` importa um símbolo.
Pacote é uma pasta com `__init__.py` (em versões modernas pode não ser obrigatório para namespace packages).
**pip x stdlib**: `pip` instala bibliotecas externas; stdlib já vem com Python.
```py
import math
from pathlib import Path
print(math.sqrt(9))
print(Path('.').resolve())
```
