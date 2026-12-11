from pathlib import Path
import numpy as np
import pandas as pd


def generate_synthetic_steering_data(
    output_path: str = "data/synthetic_steering_data.csv",
    duration_sec: float = 20.0,
    dt: float = 0.02,
    max_wheel_deg: float = 32.0,
    limit_threshold_deg: float = 28.0,
    seed: int = 42,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    timestamps = np.round(np.arange(0.0, duration_sec, dt), 4)
    n = len(timestamps)

    # Direksiyonun zamana bağlı hareketi (derece cinsinden nominal açı)
    steering_deg = (
        max_wheel_deg * 0.85 * np.sin(2 * np.pi * 0.12 * timestamps)
        + max_wheel_deg * 0.25 * np.sin(2 * np.pi * 0.35 * timestamps + 0.5)
    )
    steering_deg = np.clip(steering_deg, -max_wheel_deg, max_wheel_deg)

    # Non-lineerlik ve sol/sağ tekerlek tolerans farkları
    nonlin_term = 0.00045 * (steering_deg ** 3) + 0.03 * np.sin(np.deg2rad(steering_deg * 3))
    wheel_angle_left = (
        steering_deg * 1.03 + nonlin_term + rng.normal(0.0, 0.45, size=n)
    )
    wheel_angle_right = (
        steering_deg * 0.97 + nonlin_term + rng.normal(0.0, 0.45, size=n)
    )

    # Direksiyon mili potansiyometresi (0-4095 ADC, merkez ~2048)
    # Non-linear mapping + ADC gürültüsü
    adc_continuous = (
        2048.0
        + (steering_deg / max_wheel_deg) * 1650.0
        + 120.0 * np.sin(np.deg2rad(steering_deg * 2.0))
        + rng.normal(0.0, 28.0, size=n)
    )
    pot_adc_raw = np.clip(np.rint(adc_continuous), 0, 4095).astype(int)

    # Uç açı limit switch durumları
    avg_angle = 0.5 * (wheel_angle_left + wheel_angle_right)
    limit_switch_left = (avg_angle <= -limit_threshold_deg).astype(bool)
    limit_switch_right = (avg_angle >= limit_threshold_deg).astype(bool)

    df = pd.DataFrame(
        {
            "timestamp": timestamps.astype(float),
            "wheel_angle_left": np.round(wheel_angle_left, 4).astype(float),
            "wheel_angle_right": np.round(wheel_angle_right, 4).astype(float),
            "pot_adc_raw": pot_adc_raw,
            "limit_switch_left": limit_switch_left,
            "limit_switch_right": limit_switch_right,
        }
    )

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_file, index=False)
    return df


if __name__ == "__main__":
    data = generate_synthetic_steering_data()
    print(f"Üretilen satır sayısı: {len(data)}")
    print("Sol limit aktif satır:", int(data["limit_switch_left"].sum()))
    print("Sağ limit aktif satır:", int(data["limit_switch_right"].sum()))
    print(data.head(5))