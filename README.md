# Fetal Health — Backend API & ML Model

Serviço backend em **FastAPI** e **PostgreSQL 16** para previsão de saúde fetal (`fetal_health`) a partir de indicadores de cardiotocografia, orquestrado via **Docker Compose** junto ao repositório irmão do [Frontend](https://github.com/maloisio/mvp3-fetal-health-frontend). (`../mvp3-fetal-health-frontend`).

---

## Arquitetura e Serviços

A orquestração fica na raiz deste repositório (`docker-compose.yml`), gerenciando três serviços:

* **`db` (PostgreSQL 16):** Armazena o histórico de predições realizadas pela aplicação.
* **`api` (FastAPI):** Expõe os endpoints REST, carrega o modelo serializado e persiste os resultados no banco.
* **`frontend` (React / Nginx):** Buildado a partir do contexto relativo `../mvp3-fetal-health-frontend` e servido via Nginx.

---

## Dataset e Modelo de Machine Learning

### Dataset (`model/dataset/fetal_health.csv`)

Baseado no dataset *Fetal Health Classification*, contendo registros de cardiotocografia com a coluna alvo `fetal_health`:

* `1` — **Normal**
* `2` — **Suspect**
* `3` — **Pathological**

Para simplificar a entrada na API e na interface web, o pipeline utiliza **4 features** principais:

| Variável na API / Código | Coluna no CSV | Descrição |
| :--- | :--- | :--- |
| `baseline_value` | `baseline value` | Linha de base dos batimentos cardíacos fetais (FHR) |
| `accelerations` | `accelerations` | Acelerações por segundo |
| `fetal_movement` | `fetal_movement` | Movimentos fetais por segundo |
| `uterine_contractions` | `uterine_contractions` | Contrações uterinas por segundo |

### Modelo (`model/modelo_saude_fetal.joblib`)

A classe `FetalHealthPredictor` (`app/ml/predictor.py`) carrega o estimador/pipeline salvo em `model/modelo_saude_fetal.joblib`, monta um `pandas.DataFrame` com os nomes exatos das 4 colunas (`baseline value`, `accelerations`, `fetal_movement`, `uterine_contractions`) e retorna a classe prevista como `int` (`1`, `2` ou `3`).

> **Nota sobre divisão treino/teste:** Para evitar vazamento de dados na validação automatizada, exporte o conjunto de teste separado do `train_test_split` (ex.: `model/dataset/fetal_health_test.csv`) em vez de avaliar o modelo sobre todo o `fetal_health.csv`.

---

## Instalação do Zero (Primeira Execução)

Siga este guia para clonar os dois repositórios e subir toda a aplicação do zero via **Docker Compose**.

### 1. Estrutura de diretórios

Crie uma pasta base e clone os dois repositórios lado a lado (o `docker-compose.yml` do backend aponta para `../mvp3-fetal-health-frontend`):

```text
fetal-health-app/
├── mvp3-fetal-health-backend/
└── mvp3-fetal-health-frontend/
```

```bash
mkdir fetal-health-app && cd fetal-health-app
git clone https://github.com/maloisio/mvp3-fetal-health-backend.git
git clone https://github.com/maloisio/mvp3-fetal-health-frontend.git
```

### 2. Buildar e subir tudo do zero

Na raiz do repositório backend (mvp3-fetal-health-backend), construa as imagens sem cache e suba os serviços (db, api e frontend):

```bash
cd mvp3-fetal-health-backend
docker compose build --no-cache && docker compose up -d
```

### 3. Acessando o Frontend

Após subir os containrs, acesse a aplicação pelo endereço http://localhost:5173.

# Testes Automatizados do Modelo de Saúde Fetal

## Testes com `pytest`

A suíte automatizada localizada em `app/tests/test_predictor.py` valida o contrato de predição, o carregamento do modelo serializado e o desempenho mínimo do algoritmo antes de promover ou substituir o artefato `model/modelo_saude_fetal.joblib`.

## Objetivo e Critério de Implantação

Sempre que o modelo for retreinado ou substituído em `model/modelo_saude_fetal.joblib`, execute os testes com `pytest` antes de realizar o rebuild da imagem Docker ou iniciar a aplicação.

Caso a métrica de acurácia fique abaixo do limite configurado em `MIN_MODEL_ACCURACY`, o teste falhará, impedindo a adoção de um modelo que não atenda aos requisitos mínimos de desempenho.


## Como Executar os Testes

Na raiz do repositório backend (`mvp3-fetal-health-backend`), execute:

```bash
docker compose exec backend python -m pytest -v
```

## O que a Suíte de Testes Verifica

A suíte `app/tests/test_predictor.py` contempla quatro verificações principais:

### 1. Contrato de entrada e saída

**Teste:** `test_predict_sends_exact_feature_columns_and_values`

Utiliza um classificador simulado (*dummy*) para verificar se o método `FetalHealthPredictor.predict(...)`:

- Envia um `pandas.DataFrame` para o classificador.
- Utiliza exatamente as seguintes colunas:
  - `baseline value`
  - `accelerations`
  - `fetal_movement`
  - `uterine_contractions`
- Preserva corretamente os valores numéricos recebidos.
- Retorna um resultado do tipo `int`.

### 2. Arquivo de modelo ausente

**Teste:** `test_from_joblib_raises_file_not_found_for_missing_path`

Garante que o método `FetalHealthPredictor.from_joblib(...)` lance uma exceção `FileNotFoundError` quando o caminho informado para o arquivo do modelo não existir.

### 3. Carregamento e classe válida do modelo real

**Teste:** `test_real_model_loads_and_returns_valid_class`

Realiza o carregamento do modelo real localizado em:

`model/modelo_saude_fetal.joblib`

Em seguida, executa uma predição e verifica se o resultado:

- É do tipo `int`.
- Pertence ao conjunto `{1, 2, 3}`.

As classes representam:

| Classe | Classificação |
|---|---|
| 1 | Normal |
| 2 | Suspect |
| 3 | Pathological |

### 4. Limite mínimo de acurácia

**Teste:** `test_real_model_meets_minimum_accuracy`

Carrega o conjunto de avaliação localizado, por padrão, em:

`model/dataset/fetal_health_test.csv`

O teste verifica:

- A existência das colunas obrigatórias.
- A realização das predições sobre os dados de avaliação.
- O cálculo da acurácia por meio de `accuracy_score`.
- O atendimento ao limite mínimo configurado em `MIN_MODEL_ACCURACY`.

A condição obrigatória para aprovação é:

```python
accuracy_score(y_true, y_pred) >= MIN_MODEL_ACCURACY
```




