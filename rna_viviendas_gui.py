
"""
Interfaz gráfica para el trabajo integrador:
Predicción del precio de viviendas mediante Redes Neuronales Artificiales (RNA)

- Genera datos sintéticos como en el informe.
- Entrena dos modelos MLP.
- Muestra métricas en pantalla.
- Guarda gráficos y CSV en una carpeta local.
- Permite estimar el precio de una vivienda ingresando sus datos.

Requisitos:
    pip install numpy pandas matplotlib scikit-learn
"""

from __future__ import annotations

import os
import sys
import subprocess
from pathlib import Path
import tkinter as tk
from tkinter import ttk, messagebox

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

# Matplotlib se importa después de fijar el backend TkAgg para poder usarlo
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt


RANDOM_STATE = 42
N_SAMPLES = 2000
BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "salidas_rna"
OUT_DIR.mkdir(exist_ok=True)


def generar_dataset(random_state: int = RANDOM_STATE, n: int = N_SAMPLES) -> pd.DataFrame:
    rng = np.random.RandomState(random_state)

    superficie = rng.normal(95, 35, n).clip(28, 260)
    antiguedad = rng.uniform(0, 50, n)
    ambientes = np.round(rng.normal(3.2, 1.1, n)).clip(1, 7)
    dist_centro = rng.exponential(6, n).clip(0.2, 35)
    ingreso_zona = rng.normal(4.5, 1.8, n).clip(1, 12)
    espacios_verdes = rng.uniform(0, 10, n)

    precio = (
        35000
        + 950 * superficie
        - 600 * antiguedad
        + 8000 * ambientes
        - 2200 * dist_centro
        + 9500 * ingreso_zona
        + 1500 * espacios_verdes
        + rng.normal(0, 18000, n)
    ).clip(40000, None)

    return pd.DataFrame(
        {
            "superficie_m2": superficie.round(1),
            "antiguedad": antiguedad.round(1),
            "ambientes": ambientes,
            "distancia_centro_km": dist_centro.round(2),
            "ingreso_medio_zona": ingreso_zona.round(2),
            "espacios_verdes_idx": espacios_verdes.round(2),
            "precio": precio.round(0),
        }
    )


def metricas(y_true, y_pred, nombre: str) -> dict:
    mse = mean_squared_error(y_true, y_pred)
    rmse = float(np.sqrt(mse))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    return {"modelo": nombre, "MSE": mse, "RMSE": rmse, "MAE": mae, "R2": r2}


def entrenar_modelos():
    df = generar_dataset()

    X = df.drop(columns=["precio"])
    y = df["precio"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )

    scaler_X = StandardScaler()
    X_train_s = scaler_X.fit_transform(X_train)
    X_test_s = scaler_X.transform(X_test)

    scaler_y = StandardScaler()
    y_train_s = scaler_y.fit_transform(y_train.values.reshape(-1, 1)).ravel()

    modelo_1 = MLPRegressor(
        hidden_layer_sizes=(8,),
        activation="relu",
        solver="adam",
        learning_rate_init=0.01,
        max_iter=500,
        random_state=RANDOM_STATE,
        early_stopping=True,
        n_iter_no_change=15,
    )
    modelo_1.fit(X_train_s, y_train_s)
    pred_1_s = modelo_1.predict(X_test_s)
    pred_1 = scaler_y.inverse_transform(pred_1_s.reshape(-1, 1)).ravel()

    modelo_2 = MLPRegressor(
        hidden_layer_sizes=(32, 16),
        activation="relu",
        solver="adam",
        learning_rate_init=0.005,
        max_iter=800,
        random_state=RANDOM_STATE,
        early_stopping=True,
        n_iter_no_change=20,
    )
    modelo_2.fit(X_train_s, y_train_s)
    pred_2_s = modelo_2.predict(X_test_s)
    pred_2 = scaler_y.inverse_transform(pred_2_s.reshape(-1, 1)).ravel()

    m1 = metricas(y_test, pred_1, "Modelo 1 (RNA simple, 1 capa oculta - 8 neuronas)")
    m2 = metricas(y_test, pred_2, "Modelo 2 (RNA profunda, 2 capas ocultas - 32/16 neuronas)")

    resultados = pd.DataFrame([m1, m2])
    resultados.to_csv(OUT_DIR / "resultados_metricas.csv", index=False)

    precio_prom_usd = float(y_test.mean())
    resumen = (
        f"Precio promedio real (test): USD {precio_prom_usd:,.0f}\n"
        f"Error promedio Modelo 1 (MAE): USD {m1['MAE']:,.0f}\n"
        f"Error promedio Modelo 2 (MAE): USD {m2['MAE']:,.0f}\n"
        f"Épocas Modelo 1: {modelo_1.n_iter_}\n"
        f"Épocas Modelo 2: {modelo_2.n_iter_}\n"
    )
    (OUT_DIR / "resumen.txt").write_text(resumen, encoding="utf-8")

    # Gráficos
    plt.rcParams.update({"font.size": 11, "figure.dpi": 150})

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(modelo_1.loss_curve_, label="Modelo 1 (1 capa, 8 neuronas)", linewidth=2)
    ax.plot(modelo_2.loss_curve_, label="Modelo 2 (2 capas, 32-16 neuronas)", linewidth=2)
    ax.set_xlabel("Épocas de entrenamiento")
    ax.set_ylabel("Pérdida")
    ax.set_title("Evolución del error durante el entrenamiento")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "curva_perdida.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.scatter(y_test, pred_1, alpha=0.35, s=15)
    lims = [min(y_test.min(), pred_1.min()), max(y_test.max(), pred_1.max())]
    ax.plot(lims, lims, "k--", linewidth=1.5)
    ax.set_xlabel("Precio real (USD)")
    ax.set_ylabel("Precio predicho (USD)")
    ax.set_title("Modelo 1: Predicho vs. Real")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "pred_vs_real_modelo1.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.scatter(y_test, pred_2, alpha=0.35, s=15)
    lims = [min(y_test.min(), pred_2.min()), max(y_test.max(), pred_2.max())]
    ax.plot(lims, lims, "k--", linewidth=1.5)
    ax.set_xlabel("Precio real (USD)")
    ax.set_ylabel("Precio predicho (USD)")
    ax.set_title("Modelo 2: Predicho vs. Real")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "pred_vs_real_modelo2.png")
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(11, 4))
    for i, met in enumerate(["RMSE", "MAE", "R2"]):
        valores = [m1[met], m2[met]]
        axes[i].bar(["Modelo 1", "Modelo 2"], valores)
        axes[i].set_title(met)
        for j, v in enumerate(valores):
            axes[i].text(j, v, f"{v:.3f}", ha="center", va="bottom", fontsize=9)
        axes[i].grid(alpha=0.3, axis="y")
    fig.suptitle("Comparación de métricas entre modelos")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "comparacion_metricas.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    corr = df.corr(numeric_only=True)["precio"].drop("precio").sort_values()
    colors_corr = ["#C0392B" if v < 0 else "#2E75B6" for v in corr.values]
    ax.barh(corr.index, corr.values, color=colors_corr)
    ax.set_xlabel("Correlación con el precio")
    ax.set_title("Relación de cada variable con el precio")
    ax.grid(alpha=0.3, axis="x")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "correlacion_variables.png")
    plt.close(fig)

    return {
        "df": df,
        "X_columns": list(X.columns),
        "scaler_X": scaler_X,
        "scaler_y": scaler_y,
        "modelo_1": modelo_1,
        "modelo_2": modelo_2,
        "m1": m1,
        "m2": m2,
        "resultados": resultados,
        "resumen": resumen,
    }


def predecir_precio(modelo, scaler_X, scaler_y, valores: dict) -> float:
    columnas = ["superficie_m2", "antiguedad", "ambientes", "distancia_centro_km", "ingreso_medio_zona", "espacios_verdes_idx"]
    x = pd.DataFrame([[valores[c] for c in columnas]], columns=columnas)
    x_s = scaler_X.transform(x)
    pred_s = modelo.predict(x_s)
    pred = scaler_y.inverse_transform(np.array(pred_s).reshape(-1, 1)).ravel()[0]
    return float(pred)


def abrir_carpeta(path: Path):
    try:
        if sys.platform.startswith("win"):
            os.startfile(path)  # type: ignore[attr-defined]
        elif sys.platform == "darwin":
            subprocess.Popen(["open", str(path)])
        else:
            subprocess.Popen(["xdg-open", str(path)])
    except Exception as e:
        messagebox.showerror("Error", f"No se pudo abrir la carpeta:\n{e}")


class HousingApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Predicción del precio de viviendas - RNA")
        self.geometry("980x700")
        self.minsize(920, 650)

        self.state_data = None

        self._build_ui()

    def _build_ui(self):
        root = ttk.Frame(self, padding=12)
        root.pack(fill="both", expand=True)

        title = ttk.Label(
            root,
            text="Predicción del precio de viviendas mediante RNA",
            font=("Segoe UI", 16, "bold"),
        )
        title.pack(anchor="w", pady=(0, 10))

        subtitle = ttk.Label(
            root,
            text="Entrená los modelos, revisá las métricas y estimá una vivienda con tus propios datos.",
        )
        subtitle.pack(anchor="w", pady=(0, 12))

        top = ttk.Frame(root)
        top.pack(fill="x", pady=(0, 10))

        btn_train = ttk.Button(top, text="Entrenar modelos", command=self.entrenar)
        btn_train.pack(side="left", padx=(0, 8))

        btn_folder = ttk.Button(top, text="Abrir carpeta de salida", command=lambda: abrir_carpeta(OUT_DIR))
        btn_folder.pack(side="left", padx=(0, 8))

        btn_clear = ttk.Button(top, text="Limpiar salida", command=self.limpiar_salida)
        btn_clear.pack(side="left", padx=(0, 8))

        content = ttk.Frame(root)
        content.pack(fill="both", expand=True)

        left = ttk.LabelFrame(content, text="Datos de la vivienda", padding=10)
        left.pack(side="left", fill="y", padx=(0, 10))

        self.entries = {}
        campos = [
            ("superficie_m2", "Superficie (m²)", "95"),
            ("antiguedad", "Antigüedad (años)", "12"),
            ("ambientes", "Ambientes", "3"),
            ("distancia_centro_km", "Distancia al centro (km)", "4"),
            ("ingreso_medio_zona", "Ingreso medio zona", "4.5"),
            ("espacios_verdes_idx", "Espacios verdes (0-10)", "6"),
        ]
        for key, label, default in campos:
            row = ttk.Frame(left)
            row.pack(fill="x", pady=5)
            ttk.Label(row, text=label, width=24).pack(side="left")
            entry = ttk.Entry(row, width=14)
            entry.insert(0, default)
            entry.pack(side="left")
            self.entries[key] = entry

        ttk.Button(left, text="Predecir precio", command=self.predecir).pack(fill="x", pady=(10, 0))

        right = ttk.Frame(content)
        right.pack(side="left", fill="both", expand=True)

        self.text = tk.Text(right, wrap="word", height=18)
        self.text.pack(fill="both", expand=True)
        self.text.insert(
            "end",
            "Primero presioná 'Entrenar modelos'.\n"
            f"Los resultados se guardan en:\n{OUT_DIR}\n\n"
        )

        bottom = ttk.LabelFrame(root, text="Salida / métricas", padding=10)
        bottom.pack(fill="both", expand=False, pady=(10, 0))

        self.resumen_var = tk.StringVar(value="Sin ejecutar todavía.")
        ttk.Label(bottom, textvariable=self.resumen_var, justify="left").pack(anchor="w")

    def log(self, msg: str):
        self.text.insert("end", msg + "\n")
        self.text.see("end")
        self.update_idletasks()

    def limpiar_salida(self):
        if OUT_DIR.exists():
            for item in OUT_DIR.iterdir():
                try:
                    if item.is_file():
                        item.unlink()
                except Exception:
                    pass
        self.text.delete("1.0", "end")
        self.resumen_var.set("Salida limpiada.")
        messagebox.showinfo("Listo", "Se limpió la carpeta de salida.")

    def entrenar(self):
        try:
            self.text.delete("1.0", "end")
            self.log("Entrenando modelos...")

            self.state_data = entrenar_modelos()

            m1 = self.state_data["m1"]
            m2 = self.state_data["m2"]

            self.log("\n--- Modelo 1 ---")
            self.log(f"RMSE: {m1['RMSE']:.2f}")
            self.log(f"MAE : {m1['MAE']:.2f}")
            self.log(f"R²  : {m1['R2']:.4f}")

            self.log("\n--- Modelo 2 ---")
            self.log(f"RMSE: {m2['RMSE']:.2f}")
            self.log(f"MAE : {m2['MAE']:.2f}")
            self.log(f"R²  : {m2['R2']:.4f}")

            self.resumen_var.set(
                "Entrenamiento completado. Revisá los gráficos y el CSV en la carpeta de salida."
            )
            messagebox.showinfo("Éxito", "Modelos entrenados y resultados guardados.")
        except Exception as e:
            messagebox.showerror("Error", f"No se pudo entrenar el modelo:\n{e}")

    def predecir(self):
        if self.state_data is None:
            messagebox.showwarning("Atención", "Primero entrená los modelos.")
            return

        try:
            valores = {
                k: float(self.entries[k].get())
                for k in self.entries
            }

            if valores["ambientes"] < 1:
                raise ValueError("Ambientes debe ser al menos 1.")

            pred1 = predecir_precio(
                self.state_data["modelo_1"],
                self.state_data["scaler_X"],
                self.state_data["scaler_y"],
                valores,
            )
            pred2 = predecir_precio(
                self.state_data["modelo_2"],
                self.state_data["scaler_X"],
                self.state_data["scaler_y"],
                valores,
            )

            msg = (
                f"Predicción Modelo 1: USD {pred1:,.0f}\n"
                f"Predicción Modelo 2: USD {pred2:,.0f}\n"
            )
            self.log("\n" + msg)
            self.resumen_var.set(msg.strip())
        except Exception as e:
            messagebox.showerror("Error", f"Datos inválidos:\n{e}")


if __name__ == "__main__":
    app = HousingApp()
    app.mainloop()
