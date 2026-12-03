# TEST 8 — Procedimiento corregido y verificable (Unidad 4)
# Diagnóstico y eliminación de fuga de información (data leakage) por grupos (beam_id).
import json
import sys
import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, root_mean_squared_error


def baseline_euler_bernoulli_mm(df_sub: pd.DataFrame) -> np.ndarray:
    """
    Calcula la flecha máxima en el extremo libre de una viga en voladizo
    con carga puntual P en la punta según teoría de Euler-Bernoulli:
        delta = (P * L^3) / (3 * E * I),   con I = (b * h^3) / 12.
    Entradas en unidades SI (m, Pa, N); salida convertida a milímetros (mm).
    """
    I_m4 = df_sub["b_m"] * (df_sub["h_m"] ** 3) / 12.0
    delta_m = (df_sub["P_N"] * (df_sub["L_m"] ** 3)) / (3.0 * df_sub["E_Pa"] * I_m4)
    return (delta_m * 1000.0).to_numpy()


def main() -> None:
    df = pd.read_csv("datos_vigas_test08.csv")

    features = ["L_m", "b_m", "h_m", "E_Pa", "P_N"]
    X = df[features].to_numpy()
    y = df["delta_mm"].to_numpy()
    groups = df["beam_id"].to_numpy()

    # 1. Partición por grupos mutuamente excluyentes (beam_id) ANTES de escalar
    # test_size=0.25 sobre 12 vigas -> 9 vigas (45 filas) en train y 3 vigas (15 filas) en test
    gss = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=7)
    train_idx, test_idx = next(gss.split(X, y, groups=groups))

    X_train_raw, X_test_raw = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
    g_train, g_test = groups[train_idx], groups[test_idx]

    # 2. Prueba automática verificable de no solapamiento de grupos
    train_beams = sorted(set(g_train.tolist()))
    test_beams = sorted(set(g_test.tolist()))
    overlap = sorted(set(train_beams).intersection(set(test_beams)))
    assert len(overlap) == 0, f"FUGA DETECTADA: vigas compartidas {overlap}"
    assert len(train_beams) + len(test_beams) == df["beam_id"].nunique()

    # 3. Ajuste del escalador ÚNICAMENTE con el conjunto de entrenamiento (train)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_raw)
    X_test = scaler.transform(X_test_raw)

    # 4. Referencia física independiente de etiquetas (Baseline Euler-Bernoulli)
    y_pred_eb_test = baseline_euler_bernoulli_mm(df.iloc[test_idx])
    mae_eb = float(mean_absolute_error(y_test, y_pred_eb_test))
    rmse_eb = float(root_mean_squared_error(y_test, y_pred_eb_test))

    report = {
        "versiones": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "origen_datos": df["origen"].unique().tolist(),
        "particion": {
            "metodo": "GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=7)",
            "n_vigas_total": int(df["beam_id"].nunique()),
            "n_filas_total": int(len(df)),
            "train_beams": train_beams,
            "n_vigas_train": len(train_beams),
            "shape_X_train": list(X_train.shape),
            "test_beams": test_beams,
            "n_vigas_test": len(test_beams),
            "shape_X_test": list(X_test.shape),
            "interseccion_beam_id": overlap,
            "check_disjuntos_ok": len(overlap) == 0,
        },
        "escalador_train": {
            "features": features,
            "mean_train": [round(float(v), 6) for v in scaler.mean_],
            "scale_train": [round(float(v), 6) for v in scaler.scale_],
        },
        "baseline_fisico_test": {
            "modelo": "Euler-Bernoulli voladizo: delta = P*L^3 / (3*E*I)",
            "MAE_mm": round(mae_eb, 6),
            "RMSE_mm": round(rmse_eb, 6),
        },
    }

    with open("salida_control_test08.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print("=== VERIFICACIÓN DE PARTICIÓN POR GRUPO (beam_id) ===")
    print(f"Train ({len(train_beams)} vigas, {X_train.shape[0]} filas): {train_beams}")
    print(f"Test  ({len(test_beams)} vigas, {X_test.shape[0]} filas): {test_beams}")
    print(f"Intersección train ∩ test: {overlap} -> OK (conjuntos disjuntos)")
    print(f"Baseline Euler-Bernoulli en Test -> MAE: {mae_eb:.6f} mm | RMSE: {rmse_eb:.6f} mm")


if __name__ == "__main__":
    main()
