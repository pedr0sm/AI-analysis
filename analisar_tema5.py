import sys
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix, classification_report,
    ConfusionMatrixDisplay, RocCurveDisplay)

from config import (
    RANDOM_STATE, TEST_SIZE, VALIDATION_SIZE, LIMIARES,
    CUSTO_FP, CUSTO_FN, N_ESTIMATORS, MAX_ITER,
    N_JOBS, OUTPUT_DIR, EXCEL_PADRAO, CV_FOLDS
)


# ---------------------------------------------------------------------
# ANALISE EXPLORATORIA (EDA)
# ---------------------------------------------------------------------
def guardar_grafico(fig, caminho):
    """Guarda um grafico e liberta a memoria utilizada pelo Matplotlib."""
    fig.tight_layout()
    fig.savefig(caminho, dpi=160, bbox_inches="tight")
    plt.close(fig)


def grafico_distribuicao_classes(df, coluna_alvo, titulo, caminho):
    """Representa a distribuicao das classes, incluindo contagens e percentagens."""
    contagens = df[coluna_alvo].value_counts(dropna=False)
    percentagens = df[coluna_alvo].value_counts(normalize=True, dropna=False) * 100

    fig, ax = plt.subplots(figsize=(7, 4))
    barras = ax.bar(contagens.index.astype(str), contagens.values)
    ax.set_title(titulo)
    ax.set_xlabel("Classe")
    ax.set_ylabel("Número de registos")
    ax.grid(axis="y", alpha=0.25)

    for barra, classe in zip(barras, contagens.index):
        pct = percentagens.loc[classe]
        ax.annotate(
            f"{int(barra.get_height())} ({pct:.1f}%)",
            (barra.get_x() + barra.get_width() / 2, barra.get_height()),
            ha="center", va="bottom", fontsize=9
        )
    guardar_grafico(fig, caminho)


def grafico_boxplots_por_classe(df, alvo, features, titulo, caminho):
    """Compara a distribuicao de features numericas entre as classes."""
    features_validas = [f for f in features if f in df.columns]
    if not features_validas:
        return

    classes = sorted(df[alvo].dropna().unique(), key=str)
    fig, axes = plt.subplots(
        len(features_validas), 1,
        figsize=(8, max(3.2, 2.8 * len(features_validas))),
        squeeze=False
    )

    for ax, feature in zip(axes[:, 0], features_validas):
        dados = [
            df.loc[df[alvo] == classe, feature].dropna().values
            for classe in classes
        ]
        try:
            ax.boxplot(dados, tick_labels=[str(c) for c in classes], showfliers=False)
        except TypeError:  # Compatibilidade com versoes anteriores do Matplotlib
            ax.boxplot(dados, labels=[str(c) for c in classes], showfliers=False)
        ax.set_title(feature, fontsize=14)
        ax.tick_params(axis="both", labelsize=12)
        ax.grid(axis="y", alpha=0.25)

    axes[-1, 0].set_xlabel(f"Classe ({alvo})", fontsize=13)
    fig.suptitle(titulo, fontsize=15, y=1.01)

    guardar_grafico(fig, caminho)


def grafico_correlacoes(df, alvo, titulo, caminho):
    """Cria uma matriz de correlacao das variaveis numericas e do alvo."""
    numericos = df.select_dtypes(include="number").copy()
    if alvo in df.columns and alvo not in numericos.columns:
        numericos[alvo] = pd.to_numeric(df[alvo], errors="coerce")

    # Exclui identificadores numericos quando existam; nao sao medidas do fenomeno.
    excluir = [c for c in ["id_fluxo", "id_email"] if c in numericos.columns]
    numericos = numericos.drop(columns=excluir, errors="ignore")
    corr = numericos.corr()

    if corr.empty:
        return

    fig, ax = plt.subplots(figsize=(max(8, len(corr.columns) * 0.65),
                                    max(6, len(corr.columns) * 0.55)))
    imagem = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(len(corr.columns)))
    ax.set_yticks(range(len(corr.columns)))
    ax.set_xticklabels(corr.columns, rotation=75, ha="right", fontsize=8)
    ax.set_yticklabels(corr.columns, fontsize=8)
    ax.set_title(titulo)
    fig.colorbar(imagem, ax=ax, label="Correlação")
    guardar_grafico(fig, caminho)
    corr.to_csv(caminho.parent / f"{caminho.stem}_valores.csv", encoding="utf-8-sig")


def analisar_qualidade_dados(df, nome, pasta):
    """Guarda dimensoes, tipos, valores em falta, duplicados e estatisticas."""
    resumo = pd.DataFrame({
        "coluna": df.columns,
        "tipo": [str(df[c].dtype) for c in df.columns],
        "valores_em_falta": [int(df[c].isna().sum()) for c in df.columns],
        "percentagem_em_falta": [float(df[c].isna().mean() * 100) for c in df.columns],
        "valores_unicos": [int(df[c].nunique(dropna=True)) for c in df.columns]
    })
    resumo.to_csv(pasta / f"{nome}_qualidade_dados.csv", index=False, encoding="utf-8-sig")

    numericos = df.select_dtypes(include="number")
    if not numericos.empty:
        numericos.describe().T.to_csv(
            pasta / f"{nome}_estatisticas_numericas.csv", encoding="utf-8-sig"
        )

    return {
        "Conjunto": nome,
        "Numero de registos": len(df),
        "Numero de variaveis": len(df.columns),
        "Registos duplicados": int(df.duplicated().sum()),
        "Total de valores em falta": int(df.isna().sum().sum())
    }


def executar_analise_exploratoria(rede, emails, pasta):
    """Executa e guarda a EDA dos dois conjuntos de dados fornecidos."""
    pasta_graficos = pasta / "graficos"
    pasta_graficos.mkdir(parents=True, exist_ok=True)

    # 1. Qualidade e estatisticas gerais
    qualidade = [
        analisar_qualidade_dados(rede, "trafego_rede", pasta),
        analisar_qualidade_dados(emails, "emails_phishing", pasta)
    ]
    pd.DataFrame(qualidade).to_csv(
        pasta / "resumo_qualidade_dados.csv", index=False, encoding="utf-8-sig"
    )
    rede_g = rede.copy()
    rede_g["ataque"] = rede_g["ataque"].map({0: "Normal", 1: "Ataque"})
    rede_g["classe"] = rede_g["classe"].replace({"normal": "Normal", "Exfiltracao": "Exfiltração"})
    emails_g = emails.copy()
    emails_g["phishing"] = emails_g["phishing"].map({0: "Legítimo", 1: "Phishing"})
    # 2. Distribuicao binaria e multiclasse
    grafico_distribuicao_classes(
        rede, "ataque", "Tráfego de rede: normal vs. ataque",
        pasta_graficos / "rede_distribuicao_binaria.png"
    )
    grafico_distribuicao_classes(
        rede_g, "classe", "Tráfego de rede: distribuição multiclasse",
        pasta_graficos / "rede_distribuicao_multiclasse.png"
    )
    grafico_distribuicao_classes(
        emails_g, "phishing", "Emails: legítimo vs. phishing",
        pasta_graficos / "email_distribuicao_classes.png"
    )

    # Guardar contagens e percentagens das classes em formato tabular.
    distribuicoes = []
    for nome, df, alvo in [
        ("trafego_rede_binario", rede, "ataque"),
        ("trafego_rede_multiclasse", rede, "classe"),
        ("emails_phishing", emails, "phishing")
    ]:
        contagens = df[alvo].value_counts(dropna=False)
        for classe, quantidade in contagens.items():
            distribuicoes.append({
                "Conjunto": nome,
                "Classe": str(classe),
                "Quantidade": int(quantidade),
                "Percentagem": float(quantidade / len(df) * 100)
            })
    pd.DataFrame(distribuicoes).to_csv(
        pasta / "distribuicao_classes.csv", index=False, encoding="utf-8-sig"
    )

    # 3. Comparacao de features relevantes entre classes.
    grafico_boxplots_por_classe(
        rede_g, "classe",
        ["duracao_s", "bytes_enviados", "taxa_erro_syn",
         "portas_destino_distintas_60s", "tentativas_login_falhadas"],
        "Tráfego de rede: distribuição de variáveis por tipo de tráfego",
        pasta_graficos / "rede_features_por_classe.png"
    )
    grafico_boxplots_por_classe(
        emails_g, "phishing",
        ["n_links", "n_palavras_urgencia", "comprimento_corpo"],
        "Emails: distribuição de variáveis por classe",
        pasta_graficos / "email_features_por_classe.png"
    )

    # 4. Correlacoes entre variaveis numericas.
    grafico_correlacoes(
        rede, "ataque", "Tráfego de rede: correlação entre variáveis numéricas",
        pasta_graficos / "rede_matriz_correlacao.png"
    )
    grafico_correlacoes(
        emails, "phishing", "Emails: correlação entre variáveis numéricas",
        pasta_graficos / "email_matriz_correlacao.png"
    )

    print("\n=== ANALISE EXPLORATORIA ===")
    print(pd.DataFrame(qualidade).to_string(index=False))
    print("Relatorios e graficos exploratorios guardados em:", pasta)


# ---------------------------------------------------------------------
# TREINO, VALIDACAO E AVALIACAO FINAL DOS MODELOS
# ---------------------------------------------------------------------
def analisar_erros_e_limiares(df, Xteste, yteste, probabilidades_teste,
                               yvalidacao, probabilidades_validacao,
                               nome, nome_modelo, pasta,
                               custo_fp=CUSTO_FP, custo_fn=CUSTO_FN):
    """Escolhe o limiar na validacao e avalia esse limiar uma unica vez no teste.

    Os custos sao pesos ilustrativos (nao valores monetarios).
    Em caso de empate no custo, prefere maior F1, depois maior recall
    e, por fim, o menor limiar.
    """
    slug_modelo = "logistica" if nome_modelo == "Regressão Logística" else "random_forest"

    y_real_val = pd.Series(yvalidacao, index=yvalidacao.index)
    prob_val = pd.Series(probabilidades_validacao, index=yvalidacao.index)

    # 1. Comparar limiares exclusivamente no conjunto de validacao.
    linhas_limiares = []
    for limiar in LIMIARES:
        prev_limiar = (prob_val >= limiar).astype(int)
        tn, fp, fn, tp = confusion_matrix(
            y_real_val, prev_limiar, labels=[0, 1]
        ).ravel()
        linhas_limiares.append({
            "Conjunto": nome,
            "Modelo": nome_modelo,
            "Limiar": limiar,
            "TN": tn, "FP": fp, "FN": fn, "TP": tp,
            "Precisao": precision_score(y_real_val, prev_limiar, zero_division=0),
            "Recall": recall_score(y_real_val, prev_limiar, zero_division=0),
            "F1": f1_score(y_real_val, prev_limiar, zero_division=0),
            "Custo_FP_unitario": custo_fp,
            "Custo_FN_unitario": custo_fn,
            "Custo_total_ilustrativo": int(fp * custo_fp + fn * custo_fn)
        })

    tabela_limiares = pd.DataFrame(linhas_limiares)
    # Escolha automática e transparente: custo mínimo; desempate por F1,
    # recall e menor limiar. A escolha não consulta o conjunto de teste.
    melhor = tabela_limiares.sort_values(
        by=["Custo_total_ilustrativo", "F1", "Recall", "Limiar"],
        ascending=[True, False, False, True]
    ).iloc[0]
    limiar_escolhido = float(melhor["Limiar"])
    tabela_limiares["Limiar_escolhido"] = (
        tabela_limiares["Limiar"] == limiar_escolhido
    )
    # Registar explicitamente se houve empate no custo minimo: nesse caso a
    # escolha resulta das regras de desempate e nao de um custo mais baixo.
    custo_minimo = tabela_limiares["Custo_total_ilustrativo"].min()
    tabela_limiares["Empatado_no_custo_minimo"] = (
        tabela_limiares["Custo_total_ilustrativo"] == custo_minimo
    )
    limiares_empatados = tabela_limiares.loc[
        tabela_limiares["Empatado_no_custo_minimo"], "Limiar"
    ].tolist()
    escolha_por_desempate = len(limiares_empatados) > 1
    tabela_limiares.to_csv(
        pasta / f"{nome}_{slug_modelo}_analise_limiares.csv",
        index=False, encoding="utf-8-sig"
    )

    # 2. Aplicar o limiar escolhido uma unica vez no conjunto de teste.
    y_real_teste = pd.Series(yteste, index=yteste.index)
    prob_teste = pd.Series(probabilidades_teste, index=yteste.index)
    y_previsto_teste = (prob_teste >= limiar_escolhido).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_real_teste, y_previsto_teste, labels=[0, 1]
    ).ravel()

    # Exportar erros do conjunto de teste segundo o limiar escolhido.
    mascara_erro = y_real_teste != y_previsto_teste
    if mascara_erro.any():
        erros = df.loc[yteste.index[mascara_erro]].copy()
        erros.insert(0, "indice_original", erros.index)
        erros["valor_real"] = y_real_teste.loc[mascara_erro].values
        erros["valor_previsto"] = y_previsto_teste.loc[mascara_erro].values
        erros["probabilidade_ataque_phishing"] = prob_teste.loc[mascara_erro].values
        erros["limiar_utilizado"] = limiar_escolhido
        erros["tipo_erro"] = [
            "Falso Positivo" if real == 0 and previsto == 1 else "Falso Negativo"
            for real, previsto in zip(erros["valor_real"], erros["valor_previsto"])
        ]
    else:
        colunas = list(df.columns) + [
            "indice_original", "valor_real", "valor_previsto",
            "probabilidade_ataque_phishing", "limiar_utilizado", "tipo_erro"
        ]
        erros = pd.DataFrame(columns=colunas)

    erros.to_csv(
        pasta / f"{nome}_{slug_modelo}_erros.csv",
        index=False, encoding="utf-8-sig"
    )

    custo_teste = int(fp * custo_fp + fn * custo_fn)
    resultado_teste = {
        "Conjunto": nome,
        "Modelo": nome_modelo,
        "Limiar_escolhido_na_validacao": limiar_escolhido,
        "TN": tn, "FP": fp, "FN": fn, "TP": tp,
        "Precisao": precision_score(y_real_teste, y_previsto_teste, zero_division=0),
        "Recall": recall_score(y_real_teste, y_previsto_teste, zero_division=0),
        "F1": f1_score(y_real_teste, y_previsto_teste, zero_division=0),
        "Custo_FP_unitario": custo_fp,
        "Custo_FN_unitario": custo_fn,
        "Custo_total_ilustrativo_teste": custo_teste,
        "Escolha_por_desempate": escolha_por_desempate,
        "Limiares_com_custo_minimo": ";".join(f"{l:.2f}" for l in limiares_empatados)
    }

    print(f"\nLimiar escolhido na validacao — {nome} / {nome_modelo}: {limiar_escolhido:.2f}")
    if escolha_por_desempate:
        print("Atencao: os limiares", limiares_empatados,
              "tiveram o mesmo custo minimo na validacao; "
              "a escolha resultou das regras de desempate (F1, recall, menor limiar).")
    print(f"Avaliacao final no teste: FP={fp}, FN={fn}, custo ilustrativo={custo_teste}")
    print("O conjunto de teste nao foi utilizado para escolher o limiar.")

    return resultado_teste, y_previsto_teste

def importancia_variaveis(pipeline, nome, nome_modelo, pasta):
    """Guarda a importancia das variaveis (Random Forest) ou os coeficientes
    (Regressao Logistica), para apoiar a interpretacao dos modelos."""
    nomes = pipeline.named_steps["preprocessamento"].get_feature_names_out()
    modelo = pipeline.named_steps["modelo"]
    slug = "logistica" if nome_modelo == "Regressão Logística" else "random_forest"

    if hasattr(modelo, "feature_importances_"):
        tabela = pd.DataFrame({"variavel": nomes,
                               "importancia": modelo.feature_importances_})
        tabela = tabela.sort_values("importancia", ascending=False)
    else:
        coef = modelo.coef_[0]
        tabela = pd.DataFrame({"variavel": nomes, "coeficiente": coef,
                               "coeficiente_absoluto": abs(coef)})
        tabela = tabela.sort_values("coeficiente_absoluto", ascending=False)

    tabela.to_csv(pasta / f"{nome}_{slug}_importancia_variaveis.csv",
                  index=False, encoding="utf-8-sig")
    return tabela


def validacao_cruzada(pipeline, X, y, nome, nome_modelo):
    """Validacao cruzada estratificada (5 folds) sobre treino + validacao.

    O conjunto de teste nao e usado. Serve para verificar se as diferencas
    entre modelos se mantem com outras divisoes dos dados, e nao apenas com
    a divisao unica usada no teste. Usa o limiar padrao de 0,5 no F1,
    precisao e recall; ROC-AUC e Average Precision nao dependem de limiar.
    """
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    metricas = {"Precisao": "precision", "Recall": "recall", "F1": "f1",
                "ROC-AUC": "roc_auc", "Average Precision": "average_precision"}
    resultados = cross_validate(clone(pipeline), X, y, cv=cv, scoring=metricas)
    linha = {"Conjunto": nome, "Modelo": nome_modelo, "Folds": CV_FOLDS}
    for nome_metrica in metricas:
        valores = resultados[f"test_{nome_metrica}"]
        linha[f"{nome_metrica}_media"] = valores.mean()
        linha[f"{nome_metrica}_desvio_padrao"] = valores.std()
    return linha


def avaliar(df, alvo, excluir, nome, pasta, rotulos_classes):
    X = df.drop(columns=[alvo] + excluir, errors="ignore")
    y = df[alvo].astype(int)
    # "string" garante compatibilidade com o pandas 3 (texto deixa de ser "object").
    categoricas = X.select_dtypes(
        include=["object", "category", "string"]
    ).columns.tolist()
    numericas = [c for c in X.columns if c not in categoricas]
    pre = ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")),
                          ("scaler", StandardScaler())]), numericas),
        # Nas categoricas, um valor em falta e tratado como categoria propria
        # ("em_falta") em vez de ser substituido pela categoria mais frequente,
        # que poderia atribuir uma categoria que nao existe no registo.
        ("cat", Pipeline([("imputer", SimpleImputer(strategy="constant",
                                                    fill_value="em_falta")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore"))]), categoricas)
    ])

    # Divisao estratificada: treino 60%, validacao 15%, teste 25%.
    Xtemp, Xteste, ytemp, yteste = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y)
    Xtreino, Xvalidacao, ytreino, yvalidacao = train_test_split(
        Xtemp, ytemp, test_size=VALIDATION_SIZE, random_state=RANDOM_STATE, stratify=ytemp)

    modelos = {
        "Regressão Logística": LogisticRegression(max_iter=MAX_ITER, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(n_estimators=N_ESTIMATORS, random_state=RANDOM_STATE,
            class_weight="balanced", min_samples_leaf=2, n_jobs=N_JOBS)
    }
    linhas, curvas, linhas_cv, linhas_por_classe = [], [], [], []

    for nome_modelo, modelo in modelos.items():
        slug_modelo = "logistica" if nome_modelo == "Regressão Logística" else "random_forest"
        pipeline = Pipeline([("preprocessamento", pre), ("modelo", modelo)])

        # Robustez: validacao cruzada apenas com treino + validacao (sem o teste).
        linhas_cv.append(validacao_cruzada(pipeline, Xtemp, ytemp, nome, nome_modelo))

        pipeline.fit(Xtreino, ytreino)
        importancia_variaveis(pipeline, nome, nome_modelo, pasta)

        # Probabilidades calculadas separadamente para validacao e teste.
        prob_validacao = pipeline.predict_proba(Xvalidacao)[:, 1]
        prob_teste = pipeline.predict_proba(Xteste)[:, 1]

        resultado_limiar, previsao_final = analisar_erros_e_limiares(
            df, Xteste, yteste, prob_teste,
            yvalidacao, prob_validacao, nome, nome_modelo, pasta,
            custo_fp=CUSTO_FP, custo_fn=CUSTO_FN
        )

        # Metricas finais no teste, usando o limiar escolhido na validacao.
        resultado_limiar.update({
            "Acurácia": accuracy_score(yteste, previsao_final),
            "ROC-AUC": roc_auc_score(yteste, prob_teste),
            "Average Precision": average_precision_score(yteste, prob_teste)
        })
        linhas.append(resultado_limiar)

        # Precisao, recall e F1 por classe (pedido no enunciado).
        relatorio = classification_report(
            yteste, previsao_final, labels=[0, 1], target_names=rotulos_classes,
            output_dict=True, zero_division=0
        )
        for classe, valores in relatorio.items():
            if isinstance(valores, dict):
                linhas_por_classe.append({
                    "Conjunto": nome, "Modelo": nome_modelo, "Classe": classe,
                    "Precisao": valores["precision"], "Recall": valores["recall"],
                    "F1": valores["f1-score"], "Suporte": int(valores["support"])
                })

        print("\n==", nome, "/", nome_modelo, "==")
        print(classification_report(yteste, previsao_final, target_names=rotulos_classes,
                                    zero_division=0))
        print("Matriz de confusao [[TN, FP], [FN, TP]]:")
        print(confusion_matrix(yteste, previsao_final, labels=[0, 1]))

        fig, ax = plt.subplots(figsize=(5, 4))
        ConfusionMatrixDisplay.from_predictions(
            yteste, previsao_final, labels=[0, 1],
            display_labels=rotulos_classes,
            values_format="d", ax=ax
        )
        limiar_usado = resultado_limiar["Limiar_escolhido_na_validacao"]
        limiar_txt = f"{limiar_usado:.2f}".replace(".", ",")
        ax.set_title(f"{nome} — {nome_modelo} (limiar {limiar_txt})")
        ax.set_xlabel("Classe prevista")
        ax.set_ylabel("Classe real")
        guardar_grafico(fig, pasta / f"{nome}_matriz_{slug_modelo}.png")

        curvas.append((nome_modelo, yteste, prob_teste))

    fig, ax = plt.subplots(figsize=(6, 4))
    for nome_modelo, yt, prob in curvas:
        disp = RocCurveDisplay.from_predictions(yt, prob, name=nome_modelo, ax=ax)
        auc_txt = f"{roc_auc_score(yt, prob):.3f}".replace(".", ",")
        disp.line_.set_label(f"{nome_modelo} (AUC = {auc_txt})")
    ax.plot([0, 1], [0, 1], "--", label="Aleatório")
    ax.set_title(f"Curva ROC — {nome}")
    ax.legend(loc="lower right")
    guardar_grafico(fig, pasta / f"{nome}_roc.png")
    return linhas, linhas_cv, linhas_por_classe


def main():
    """Executa a análise completa usando caminhos relativos à pasta do projeto."""
    pasta_projeto = Path(__file__).resolve().parent

    if len(sys.argv) > 1:
        caminho_arg = Path(sys.argv[1])
        caminho = caminho_arg if caminho_arg.is_absolute() else pasta_projeto / caminho_arg
    else:
        caminho = pasta_projeto / EXCEL_PADRAO

    if not caminho.exists():
        raise FileNotFoundError(
            f"Não encontrei o ficheiro Excel: {caminho}\n"
            "Confirma se o ficheiro está na pasta dados/ ou indica o caminho como argumento."
        )

    pasta = pasta_projeto / OUTPUT_DIR
    pasta.mkdir(parents=True, exist_ok=True)

    rede = pd.read_excel(caminho, sheet_name="Trafego_Rede")
    emails = pd.read_excel(caminho, sheet_name="Emails_Phishing")

    print("Ficheiro de dados:", caminho)
    print("Tráfego de rede:", rede.shape,
          "\nDistribuição binária:", rede["ataque"].value_counts().to_dict())
    print("Emails:", emails.shape,
          "\nDistribuição:", emails["phishing"].value_counts().to_dict())

    executar_analise_exploratoria(rede, emails, pasta)

    # tipo_anexo so esta em falta quando o email nao tem anexo (anexo == 0).
    # A falta tem significado ("sem anexo"), por isso e preenchida de forma
    # explicita apos a EDA e antes do treino. Regra fixa, sem consultar o alvo.
    if {"tipo_anexo", "anexo"}.issubset(emails.columns):
        sem_anexo = emails["tipo_anexo"].isna() & (emails["anexo"] == 0)
        emails.loc[sem_anexo, "tipo_anexo"] = "sem_anexo"
        print("tipo_anexo: preenchidos", int(sem_anexo.sum()),
              "valores em falta com 'sem_anexo' (emails sem anexo).")

    resultados, resultados_cv, resultados_por_classe = [], [], []
    for args in [
        (rede, "ataque", ["id_fluxo", "timestamp", "ip_origem", "classe"],
         "rede", pasta, ["Normal", "Ataque"]),
        (emails, "phishing",
         ["id_email", "remetente", "marca_referida", "assunto", "corpo", "url_principal"],
         "email", pasta, ["Legítimo", "Phishing"]),
    ]:
        linhas, linhas_cv, linhas_classe = avaliar(*args)
        resultados += linhas
        resultados_cv += linhas_cv
        resultados_por_classe += linhas_classe

    tabela = pd.DataFrame(resultados)
    tabela.to_csv(pasta / "metricas_modelos.csv", index=False, encoding="utf-8-sig")
    print("\nMétricas guardadas em", pasta / "metricas_modelos.csv")
    print(tabela.to_string(index=False))

    tabela_classes = pd.DataFrame(resultados_por_classe)
    tabela_classes.to_csv(pasta / "metricas_por_classe.csv", index=False, encoding="utf-8-sig")

    tabela_cv = pd.DataFrame(resultados_cv)
    tabela_cv.to_csv(pasta / "validacao_cruzada.csv", index=False, encoding="utf-8-sig")
    print(f"\n=== VALIDACAO CRUZADA ({CV_FOLDS} folds, treino + validacao, limiar 0,5) ===")
    colunas = ["Conjunto", "Modelo"] + [c for c in tabela_cv.columns
                                        if c.startswith(("F1", "ROC-AUC", "Recall"))]
    print(tabela_cv[colunas].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
