import os
import joblib
from src.data_cleaning import DataCleaner
from src.model_pipeline import ChurnModelPipeline
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingClassifier

def main():
    try:
        print("=" * 60)
        print("CUSTOMER CHURN PREDICTION")
        print("=" * 60)
        
        #  Limpieza de datos
        cleaner = DataCleaner("data/WA_Fn-UseC_-Telco-Customer-Churn.csv")
        cleaner.load_data()
        df = cleaner.clean_data()
        cleaner.save_clean_data("data/Internet_clean.csv")
        
        #  Preparar datos
        X = df.drop('Churn', axis=1)
        y = df['Churn']
        num_cols, cat_cols = cleaner.get_feature_lists()
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        print(f"\nTrain: {X_train.shape}, Test: {X_test.shape}")
        
        #  Crear pipeline
        model_pipeline = ChurnModelPipeline(random_state=42)
        preprocessor = model_pipeline.create_preprocessor(num_cols, cat_cols)
        model_pipeline.create_pipeline(preprocessor)
        
        # Random Forest (Carga inteligente para no reentrenar)
        rf_model_path = "models/best_churn_model.pkl"
        
        if os.path.exists(rf_model_path):
            print("Cargando Random Forest ya entrenado...")
            best_rf = joblib.load(rf_model_path)
        else:
            print(" Entrenando Random Forest desde cero...")
            model_pipeline.train_with_cv(X_train, y_train, cv=5)
            
            param_grid = {
                'modelo__n_estimators': [100, 150, 200],
                'modelo__max_depth': [5, 10, 15, None],
                'modelo__class_weight': ['balanced','balanced_subsample', None]
            }            
            best_rf = model_pipeline.optimize_hyperparameters(X_train, y_train, param_grid, cv=5)
            model_pipeline.save_model(best_rf, rf_model_path)
        
        # Evaluar Random Forest
        metrics_rf = model_pipeline.evaluate_model(best_rf, X_test, y_test, "Random Forest")
        
        #  Importancia de features
        model_pipeline.get_feature_importance(best_rf, num_cols, cat_cols, top_n=10)
        
        #  Gradient Boosting (modelo comparativo)
        print("\n" + "=" * 60)
        print("GRADIENT BOOSTING")
        print("=" * 60)
        
        gb_preprocessor = model_pipeline.create_preprocessor(num_cols, cat_cols)
        gb_pipeline = model_pipeline.create_pipeline(
            gb_preprocessor, 
            model=GradientBoostingClassifier(random_state=42)
        )
        
        param_grid_gb = {
            'modelo__n_estimators': [100, 150, 200],
            'modelo__max_depth': [3, 5, 7],
            'modelo__learning_rate': [0.01, 0.1, 0.2],
            'modelo__subsample': [0.8, 1.0]
        }

        model_pipeline.pipeline = gb_pipeline
        best_gb = model_pipeline.optimize_hyperparameters(X_train, y_train, param_grid_gb, cv=5)
        model_pipeline.evaluate_model(best_gb, X_test, y_test, "Gradient Boosting Optimizado")
        
        # Comparar modelos
        model_pipeline.compare_models()
        
        # Conclusión
        print("\n" + "=" * 60)
        print("CONCLUSIÓN")
        print("=" * 60)
        print(f"""
Recall Random Forest: {metrics_rf['recall']:.1%}
Recall Gradient Boosting: {model_pipeline.metrics['Gradient Boosting Optimizado']['recall']:.1%}
""")
        print("=" * 60)
        print(" PROYECTO COMPLETADO")
        print("=" * 60)
        
    except Exception as e:
        print(f"\nError general: {e}")
        raise
if __name__ == "__main__":
    main()