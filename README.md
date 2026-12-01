# Quantum Memory Benchmark

Quanto tempo um qubit supercondutor mantém energia e coerência? Neste projeto, usamos as equações de Bloch para modelar o que acontece durante a espera. Comparamos a solução analítica, a integração numérica e os circuitos simulados com Qiskit Aer.

O projeto nasceu na disciplina de Equações Diferenciais Ordinárias da UTFPR. O relatório também inclui exemplos de EDOs em Engenharia Química e um problema de difusão e reação em uma camada porosa. [Fontes do relatório](paper/)

## Resultados

Rodamos 187.392 medições no simulador. Os tempos ajustados ficaram próximos dos valores previstos pelo modelo.

| Protocolo | Previsto (µs) | Ajustado (µs) |
| --- | ---: | ---: |
| Relaxação T1 | 200,00 | 200,73 |
| Ramsey | 77,98 | 76,93 |
| Hahn Echo | 150,00 | 150,01 |

O eco preservou o contraste por mais tempo ao compensar os desvios lentos de frequência incluídos na simulação. [Gráfico dos protocolos](results/qubit/qubit_curves.png)

## Como rodar

Use Python 3.12. No Linux ou macOS, execute na raiz do repositório.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m pytest -q
python -m qmb simulate --config configs/simulation.json --out runs/local
python -m qmb analyze --input runs/local --out runs/analise
```

No PowerShell, crie o ambiente com `py -3.12 -m venv .venv` e use `.\.venv\Scripts\python.exe` para instalar e executar os comandos.

Para reproduzir o perfil da camada porosa, rode `python -m qmb part3 --out runs/camada-porosa`.

O piloto da IBM foi testado em um backend simulado. A coleta em hardware físico está pendente. [Roteiro IBM Quantum](docs/IBM_RUNBOOK.md)
