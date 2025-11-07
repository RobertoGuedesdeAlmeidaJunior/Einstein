# Dicionários (dict)
Um **dict** mapeia chaves para valores. Chaves devem ser **imutáveis** (ex.: str, int, tuple).
```py
pessoa = {"nome": "Ana", "idade": 30}
pessoa["cidade"] = "Araras"
```
## Métodos comuns
- `keys()`, `values()`, `items()`
- `get(chave, padrao)` evita KeyError
- `update({...})` mescla pares
```py
for k, v in pessoa.items():
    print(k, v)
idade = pessoa.get("idade", 0)
```
