"""Configurações centrais do projeto Tema 5."""

from pathlib import Path

# Reprodutibilidade
RANDOM_STATE = 42

# Divisão estratificada: 60% treino, 15% validação e 25% teste.
TEST_SIZE = 0.25
VALIDATION_SIZE = 0.20  # 20% dos 75% restantes = 15% do total.

# Validação cruzada estratificada (robustez da comparação entre modelos)
CV_FOLDS = 5

# Seleção do limiar na validação
LIMIARES = [0.30, 0.40, 0.50, 0.60, 0.70]

# Custos relativos ilustrativos (não são valores monetários).
CUSTO_FP = 1
CUSTO_FN = 10

# Hiperparâmetros dos modelos
MAX_ITER = 2000
N_ESTIMATORS = 300
N_JOBS = -1

# Caminhos relativos à pasta do projeto
EXCEL_PADRAO = Path("dados") / "Tema05_Deteccao_Anomalias_Seguranca.xlsx"
OUTPUT_DIR = Path("resultados_tema5")
