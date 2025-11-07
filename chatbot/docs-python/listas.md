# Listas em Python
Uma **lista** é uma coleção ordenada e mutável. Você cria com colchetes:
```py
numeros = [1, 2, 3]
```
## Operações úteis
- `append(x)`: adiciona um item ao final
- `extend(iter)`: concatena vários itens
- `insert(i, x)`: insere na posição i
- `pop([i])`: remove e retorna o item (por padrão o último)
- fatiamento: `nums[a:b:c]`
```py
nums = [1, 2, 3]
nums.append(4)        # [1, 2, 3, 4]
nums.extend([5, 6])   # [1, 2, 3, 4, 5, 6]
parte = nums[1:4]     # [2, 3, 4]
```
Dica: listas guardam **referências**; cuidado ao copiar: use `list(x)` ou `x[:]` para cópia rasa.
