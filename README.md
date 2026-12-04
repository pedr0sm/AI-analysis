# Projeto Tema 5 — Deteção de Anomalias e Ameaças de Segurança

## 1. Objetivo

Este projeto aplica técnicas de aprendizagem automática à deteção de anomalias e ameaças de segurança em dois conjuntos de dados sintéticos fornecidos para o Tema 5:

- **Tráfego de rede** (`Trafego_Rede`): classificação binária de tráfego normal/ataque e classes de ataque.
- **Emails** (`Emails_Phishing`): classificação de emails legítimos e phishing.

Os dados são sintéticos. Os resultados obtidos não devem ser interpretados como uma garantia de desempenho em redes ou sistemas reais.

## 3. Tecnologias

- Python
- pandas e NumPy
- scikit-learn
- Matplotlib
- openpyxl

As dependências estão fixadas às versões instaladas no ambiente de preparação em `requirements.txt`. O projeto foi testado com Python 3.13.5.

## 4. Metodologia

### Análise exploratória (EDA)

O programa gera:
- distribuições das classes;
- boxplots de variáveis selecionadas por classe;
- matrizes de correlação;
- estatísticas descritivas;
- relatórios de qualidade dos dados, incluindo valores em falta e duplicados.

### Modelos

São treinados dois classificadores para cada conjunto de dados:
- Regressão Logística;
- Random Forest.

O pré-processamento é realizado através de pipelines, com imputação de valores em falta, normalização de variáveis numéricas e codificação one-hot das variáveis categóricas.

Tratamento de valores em falta:
- `tipo_anexo` só está em falta quando o email não tem anexo (`anexo = 0`). Esses valores são preenchidos com a categoria `sem_anexo` antes da análise, porque a falta tem significado.
- Nas restantes variáveis categóricas, um valor em falta passa a ser a categoria `em_falta` (em vez da categoria mais frequente).
- Nas variáveis numéricas é usada a mediana.

### Treino, validação e teste

A divisão é estratificada:
- 60% treino;
- 15% validação;
- 25% teste.

Os modelos são ajustados apenas com o conjunto de treino. Os limiares candidatos são comparados no conjunto de validação. O limiar escolhido é aplicado ao conjunto de teste para a avaliação final.

O limiar escolhido é o de menor custo ilustrativo na validação. Em caso de empate, prefere-se maior F1, depois maior recall e, por fim, o menor limiar. Quando há empate, isso fica registado nas colunas `Escolha_por_desempate` e `Limiares_com_custo_minimo` de `metricas_modelos.csv` e é indicado no ecrã.

### Validação cruzada

Para verificar se as diferenças entre modelos são robustas (e não apenas fruto de uma divisão concreta dos dados), é feita uma validação cruzada estratificada com 5 folds sobre treino + validação. O conjunto de teste não é usado nesta etapa. As métricas dependentes de limiar usam o limiar padrão de 0,5.

### Análise de erros e custos

São exportados falsos positivos e falsos negativos do conjunto de teste. Os custos usados na comparação são pesos ilustrativos configuráveis (`CUSTO_FP` e `CUSTO_FN` em `config.py`), não valores monetários nem custos medidos numa organização real.

## 5. Configuração

Os parâmetros principais encontram-se em `config.py`:
- `RANDOM_STATE`: semente aleatória;
- `TEST_SIZE` e `VALIDATION_SIZE`: proporções da divisão;
- `CV_FOLDS`: número de folds da validação cruzada;
- `LIMIARES`: limiares candidatos;
- `CUSTO_FP` e `CUSTO_FN`: custos relativos ilustrativos;
- `MAX_ITER` e `N_ESTIMATORS`: hiperparâmetros dos modelos;
- `EXCEL_PADRAO` e `OUTPUT_DIR`: caminhos dos dados e resultados.

A divisão 60/15/25 resulta de reservar primeiro 25% para teste e, dos 75% restantes, 20% para validação.




## 7. Execução

A partir da pasta principal do projeto:

```bash
python analisar_tema5.py
```

O Excel padrão é lido a partir de `dados/`. Também é possível indicar outro ficheiro:

```bash
python analisar_tema5.py "dados/outro_ficheiro.xlsx"
```

Os resultados são guardados automaticamente em `resultados_tema5/`, incluindo a subpasta `graficos/`.

## 8. Ficheiros gerados

Entre os principais resultados encontram-se:
- `metricas_modelos.csv`: métricas finais no conjunto de teste (inclui indicação de empate na escolha do limiar);
- `metricas_por_classe.csv`: precisão, recall e F1 por classe no conjunto de teste;
- `validacao_cruzada.csv`: média e desvio-padrão das métricas na validação cruzada;
- `*_importancia_variaveis.csv`: importância das variáveis (Random Forest) e coeficientes (Regressão Logística);
- `*_analise_limiares.csv`: comparação dos limiares no conjunto de validação;
- `*_erros.csv`: erros do conjunto de teste para o limiar selecionado;
- relatórios CSV de qualidade e estatísticas;
- gráficos de distribuição, boxplots, correlação, matrizes de confusão e curvas ROC.

## 9. Reprodutibilidade e limitações

- A semente aleatória é centralizada em `config.py`.
- A divisão dos dados é estratificada.
- O pré-processamento está integrado nos pipelines, sendo ajustado no treino.
- O conjunto de teste não é utilizado para escolher o limiar.
- Para reproduzir exatamente o ambiente, regista também a versão do Python e as versões efetivamente instaladas das bibliotecas.
- Os custos relativos devem ser justificados para o cenário de utilização; os valores atuais são apenas ilustrativos.
- Os dados são sintéticos e podem conter padrões artificiais que tornam a classificação mais fácil do que seria em dados reais.

## 10. Execução e resolução de problemas

Se surgir um erro de módulo em falta, confirma que instalaste as dependências com `pip install -r requirements.txt` no mesmo ambiente Python usado para executar o programa.

Se o Excel não for encontrado, confirma o nome e a localização em `dados/`, ou passa o caminho correto como argumento ao executar o script.
