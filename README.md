# 📊 Customer Churn Prediction - Telecom

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.2+-orange.svg)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> Predicción de abandono de clientes (churn) para una empresa de telecomunicaciones usando Machine Learning.

---

## 📋 Tabla de Contenidos

- [Problema de Negocio](#-problema-de-negocio)
- [Dataset](#-dataset)
- [Análisis Exploratorio (EDA)](#-análisis-exploratorio-eda)
- [Metodología](#-metodología)
- [Resultados](#-resultados)
- [Conclusiones de Negocio](#-conclusiones-de-negocio)
- [Instalación y Uso](#-instalación-y-uso)
- [Estructura del Proyecto](#-estructura-del-proyecto)
- [Tecnologías](#-tecnologías)

---

## 🎯 Problema de Negocio

En el competitivo sector de las telecomunicaciones, **retener clientes es más rentante que adquirir nuevos**. El objetivo de este proyecto es:

1. **Identificar** qué clientes tienen alto riesgo de cancelar su servicio.
2. **Entender** qué factores influyen en la decisión de abandono.
3. **Proponer** acciones de retención basadas en datos.

**Métrica clave:** Maximizar el **Recall** (detectar la mayor cantidad posible de clientes en riesgo), aunque eso implique algunas falsas alarmas.

---

## 📦 Dataset

**Fuente:** [Telco Customer Churn (IBM)](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)

- **7,043 clientes** de una empresa de telecomunicaciones en California
- **21 variables** (después de eliminar `customerID`)
- **Variable objetivo:** `Churn` (Yes/No)

### Variables principales:

| Tipo | Variables |
|------|-----------|
| **Demográficas** | `gender`, `SeniorCitizen`, `Partner`, `Dependents` |
| **Servicios** | `PhoneService`, `MultipleLines`, `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies` || **Cuenta** | `Contract`, `PaperlessBilling`, `PaymentMethod` |
| **Métricas** | `tenure`, `MonthlyCharges`, `TotalCharges` |

---

## 🔍 Análisis Exploratorio (EDA)

### Distribución de Churn

El dataset está **desbalanceado**: solo el **26.5%** de los clientes cancelaron el servicio.

![Distribución de Churn](images/churn_distribution.png)

### Relación entre Cargos Mensuales y Churn

Los clientes que pagan **cargos mensuales más altos** tienden a cancelar con mayor frecuencia.

![MonthlyCharges vs Churn](images/monthly_charges_vs_churn.png)

### Tipo de Contrato vs Churn

**Hallazgo clave:** Los clientes con contratos **mes a mes** tienen una tasa de churn significativamente mayor que los que tienen contratos anuales o bienales.

![Contract vs Churn](images/contract_vs_churn.png)

### Matriz de Correlación

![Matriz de Correlación](images/correlation_matrix.png)

**Observaciones:**
- `tenure` y `TotalCharges` tienen alta correlación positiva (0.83)
- `tenure` correlaciona negativamente con `Churn` (-0.35): **más antigüedad = menos churn**
- `MonthlyCharges` correlaciona positivamente con `Churn` (0.19)

---

## 🛠️ Metodología

### Pipeline de Preprocesamiento

```python
ColumnTransformer([
    ('num', StandardScaler(), columnas_numéricas),
    ('cat', OneHotEncoder(handle_unknown='ignore'), columnas_categóricas)
])
```

### Modelos Entrenados

1. **Random Forest** (modelo principal)   - Optimizado con `GridSearchCV`
   - Hiperparámetros: `n_estimators`, `max_depth`, `class_weight`
   - Manejo de desbalance con `class_weight='balanced'`

2. **Gradient Boosting** (modelo comparativo)
   - Parámetros por defecto
   - Comparación de rendimiento

### Validación

- **Train/Test Split:** 80/20 con `stratify=y` (mantiene proporción de clases)
- **Validación Cruzada:** 5 folds
- **Métrica de optimización:** Recall

---

## 📈 Resultados

### Random Forest (Modelo Principal)

| Métrica | Valor |
|---------|-------|
| **Recall** | **78.3%** |
| Precision | 48.5% |
| F1-Score | 59.9% |
| ROC-AUC | 0.85 |

### Matriz de Confusión - Random Forest

![Matriz de Confusión RF](images/confusion_matrix_rf.png)

**Interpretación:**
- ✅ **Verdaderos Positivos:** 293 clientes detectados correctamente
- ⚠️ **Falsos Negativos:** 81 clientes que se fueron pero no detectamos
- ⚠️ **Falsos Positivos:** 311 alertas innecesarias

### Comparación de Modelos

| Modelo | Recall | Precision | F1-Score |
|--------|--------|-----------|----------|
| **Random Forest** | **0.783** | 0.485 | 0.599 |
| Gradient Boosting | 0.654 | 0.512 | 0.575 |

![Comparación de Modelos](images/model_comparison.png)

**Ganador:** Random Forest con Recall de 78.3%

### Importancia de Características

![Feature Importance](images/feature_importance.png)
**Top 5 variables más influyentes:**
1. `Contract_Month-to-month` - Contratos mes a mes
2. `tenure` - Antigüedad del cliente
3. `MonthlyCharges` - Cargo mensual
4. `TotalCharges` - Cargo total acumulado
5. `PaymentMethod_Electronic check` - Pago con cheque electrónico

---

## 💡 Conclusiones de Negocio

### Hallazgos Clave

1. **Contratos mes a mes** son el factor de riesgo #1 (5x más churn que contratos anuales)
2. **Primeros 12 meses** son críticos: clientes nuevos cancelan más
3. **Cargos mensuales altos** aumentan la probabilidad de abandono
4. **Método de pago electrónico** correlaciona con mayor churn

### Recomendaciones

1. 🎯 **Ofrecer descuentos** en los primeros 12 meses de contrato
2. 📝 **Incentivar contratos anuales** con beneficios adicionales (mes gratis, descuentos)
3. 🛡️ **Promocionar servicios de valor agregado** (Online Security, Tech Support)
4. 💳 **Diversificar métodos de pago** (tarjeta de crédito, domiciliación bancaria)
5. 📊 **Segmentar clientes** por tipo de contrato y antigüedad para campañas personalizadas

### Impacto Estimado

Si el modelo se implementa en producción:
- Detectamos al **78% de los clientes en riesgo** antes de que cancelen
- Permite activar campañas de retención **proactivas** en lugar de reactivas
- ROI estimado: **$500 ahorrados por cliente retenido** vs $10 de costo de campaña

---

## 🚀 Instalación y Uso

### Requisitos

- Python 3.8+
- pip

### Instalación

```bash
# Clonar repositorio
git clone https://github.com/leonardoglez7/churn-prediction-telecom.git
cd churn-prediction-telecom
# Crear entorno virtual (recomendado)
python -m venv venv
source venv/bin/activate  # Linux/Mac
venv\Scripts\activate     # Windows

# Instalar dependencias
pip install -r requirements.txt
```

### Ejecutar el Pipeline Completo

```bash
python main.py
```

**Salida esperada:**
1. Limpieza de datos (eliminación de nulos)
2. División Train/Test
3. Validación Cruzada (Recall CV)
4. Búsqueda de hiperparámetros (GridSearch)
5. Evaluación de Random Forest y Gradient Boosting
6. Gráficos de métricas e importancia
7. Guardado del modelo en `models/best_churn_model.pkl`

