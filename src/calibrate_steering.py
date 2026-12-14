from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# --- AYARLANABİLİR PARAMETRELER ---
INPUT_CSV_PATH = "data/synthetic_steering_data.csv"
OUTPUT_PLOT_PATH = "outputs/calibration_result.png"
FILTER_WINDOW_SIZE = 9
POLY_DEGREE = 3
ADC_MIN = 0
ADC_MAX = 4095
# ----------------------------------


def format_polynomial_equation(coeffs: np.ndarray) -> str:
    degree = len(coeffs) - 1
    terms = []
    for idx, c in enumerate(coeffs):
        power = degree - idx
        if power > 1:
            terms.append(f"({c:.6e}) * x^{power}")
        elif power == 1:
            terms.append(f"({c:.6e}) * x")
        else:
            terms.append(f"({c:.6e})")
    return "y = " + " + ".join(terms)


def run_calibration() -> None:
    df = pd.read_csv(INPUT_CSV_PATH)

    # 1. Kısıt kontrolü: ADC aralığı ve limit switch durumları
    adc_in_range = df["pot_adc_raw"].between(ADC_MIN, ADC_MAX)
    limit_active = df["limit_switch_left"].astype(bool) | df["limit_switch_right"].astype(bool)
    valid_mask = adc_in_range & (~limit_active)

    print(f"Toplam satır: {len(df)}")
    print(f"ADC aralık dışı satır: {int((~adc_in_range).sum())}")
    print(f"Limit switch aktif satır: {int(limit_active.sum())}")
    print(f"Kalibrasyona dahil edilen geçerli satır: {int(valid_mask.sum())}")

    # 2. Filtreleme (hareketli ortalama)
    adc_clamped = df["pot_adc_raw"].clip(ADC_MIN, ADC_MAX).astype(float)
    adc_filtered = adc_clamped.rolling(window=FILTER_WINDOW_SIZE, center=True, min_periods=1).mean()

    left_filtered = df["wheel_angle_left"].rolling(window=FILTER_WINDOW_SIZE, center=True, min_periods=1).mean()
    right_filtered = df["wheel_angle_right"].rolling(window=FILTER_WINDOW_SIZE, center=True, min_periods=1).mean()

    # 3. Direksiyon açısı hesabı
    steering_angle_deg = 0.5 * (left_filtered + right_filtered)

    # 4. Polinom uydurma (geçerli kısıt noktaları üzerinden)
    x_fit = adc_filtered[valid_mask].to_numpy()
    y_fit = steering_angle_deg[valid_mask].to_numpy()

    coeffs = np.polyfit(x_fit, y_fit, deg=POLY_DEGREE)
    y_pred_fit = np.polyval(coeffs, x_fit)
    rmse = float(np.sqrt(np.mean((y_fit - y_pred_fit) ** 2)))

    # Katsayı matrisi (sütun matrisi formatında)
    coeff_matrix = coeffs.reshape(-1, 1)
    equation_str = format_polynomial_equation(coeffs)

    print("\n--- POLİNOM ÇIKTISI ---")
    print("Denklem:", equation_str)
    print("Katsayılar (yüksek dereceden sabite):", coeffs)
    print("Katsayı Matrisi:\n", coeff_matrix)
    print(f"RMSE (derece): {rmse:.4f}")

    # 5. Grafik çıktısı
    out_file = Path(OUTPUT_PLOT_PATH)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 1, figsize=(10, 8))

    # Üst grafik: Zaman serisinde ham ve filtrelenmiş açı
    raw_avg_angle = 0.5 * (df["wheel_angle_left"] + df["wheel_angle_right"])
    axes[0].plot(df["timestamp"], raw_avg_angle, label="Ham Ortalama Açı", alpha=0.5)
    axes[0].plot(df["timestamp"], steering_angle_deg, label=f"Filtrelenmiş Açı (pencere={FILTER_WINDOW_SIZE})", linewidth=2)
    axes[0].set_title("Zaman Serisi: Ham vs. Filtrelenmiş Tekerlek Açısı")
    axes[0].set_xlabel("Zaman (s)")
    axes[0].set_ylabel("Açı (derece)")
    axes[0].legend()
    axes[0].grid(True)

    # Alt grafik: Polinom kalibrasyon eğrisi
    x_grid = np.linspace(x_fit.min(), x_fit.max(), 200)
    y_grid = np.polyval(coeffs, x_grid)
    axes[1].scatter(x_fit, y_fit, s=12, alpha=0.5, label="Geçerli Ölçümler")
    axes[1].plot(x_grid, y_grid, color="red", linewidth=2, label=f"Polinom Uydurma (derece={POLY_DEGREE})")
    axes[1].set_title("Potansiyometre (ADC) - Açı Polinom Kalibrasyonu")
    axes[1].set_xlabel("Filtrelenmiş pot_adc_raw")
    axes[1].set_ylabel("Açı (derece)")
    axes[1].legend()
    axes[1].grid(True)

    plt.tight_layout()
    plt.savefig(out_file, dpi=150)
    plt.close(fig)
    print(f"\nGrafik kaydedildi: {out_file}")


if __name__ == "__main__":
    run_calibration()