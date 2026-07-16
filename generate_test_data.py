import numpy as np
import pandas as pd

def generate_tabular_data(output_path='synthetic_data.csv', n_samples=1000, n_anomalies=50, random_state=42):
    np.random.seed(random_state)
    n1 = int(n_samples * 0.5)
    c1 = np.random.normal(loc=[2.0, 2.0, 2.0], scale=0.5, size=(n1, 3))
    
    n2 = int(n_samples * 0.3)
    c2 = np.random.normal(loc=[-2.0, -2.0, -2.0], scale=0.8, size=(n2, 3))
    
    n3 = n_samples - n1 - n2
    c3 = np.random.normal(loc=[5.0, -3.0, 1.0], scale=0.6, size=(n3, 3))
    
    normal_data = np.vstack([c1, c2, c3])
    anomalies = np.random.uniform(low=-10.0, high=10.0, size=(n_anomalies, 3))
    
    features = np.vstack([normal_data, anomalies])
    total_samples = n_samples + n_anomalies
    ids = [f"TX{i:04d}" for i in range(1, total_samples + 1)]
    user_types = np.random.choice(['standard', 'premium', 'guest'], size=total_samples, p=[0.6, 0.3, 0.1])
    is_true_anomaly = np.array([False] * n_samples + [True] * n_anomalies)
    
    df = pd.DataFrame({
        'transaction_id': ids,
        'user_type': user_types,
        'feature_1': features[:, 0],
        'feature_2': features[:, 1],
        'feature_3': features[:, 2],
        'is_true_anomaly': is_true_anomaly
    })
    
    df = df.sample(frac=1.0, random_state=random_state).reset_index(drop=True)
    df.to_csv(output_path, index=False)
    print(f"Generated Tabular dataset: {output_path} ({len(df)} samples)")


def generate_time_series_data(output_path='server_metrics.csv', n_days=30, random_state=42):
    """
    Generates server metrics (CPU usage) over time:
    - 24 hours per day (hourly records).
    - Daily seasonality (active daytime, passive nighttime).
    - Gradual weekly trend (slightly more traffic on weekdays).
    - Random spikes.
    - Injected persistent anomalies (representing server hanging/lockup or memory leak).
    """
    np.random.seed(random_state)
    n_hours = n_days * 24
    
    # 1. Timeline
    timestamps = pd.date_range(start='2026-06-01', periods=n_hours, freq='h')
    
    # 2. Seasonality (daily sine wave)
    hour_of_day = timestamps.hour.to_numpy()
    daily_seasonality = 15 * np.sin(2 * np.pi * hour_of_day / 24) + 40  # baseline around 40%
    
    # 3. Weekly Trend (sine wave over 7 days)
    day_of_week = timestamps.dayofweek.to_numpy()
    weekly_trend = 5 * np.sin(2 * np.pi * day_of_week / 7)
    
    # 4. Noise
    noise = np.random.normal(0, 3, n_hours)
    
    # Base CPU
    cpu = daily_seasonality + weekly_trend + noise
    
    # Ensure physical limits [0, 100]
    cpu = np.clip(cpu, 5, 95)
    
    # 5. Inject Anomalies
    is_true_anomaly = np.zeros(n_hours, dtype=bool)
    
    # Anomaly 1: Server Lockup (continuous pegging at 98% for 12 hours)
    lockup_start = 24 * 10 + 9  # Day 10, 9:00 AM
    cpu[lockup_start : lockup_start + 12] = 98.0 + np.random.normal(0, 0.5, 12)
    is_true_anomaly[lockup_start : lockup_start + 12] = True
    
    # Anomaly 2: Memory Leak spike (exponentially increasing CPU over 18 hours)
    leak_start = 24 * 22 + 2   # Day 22, 2:00 AM
    leak_profile = np.linspace(10, 50, 18)
    cpu[leak_start : leak_start + 18] += leak_profile
    is_true_anomaly[leak_start : leak_start + 18] = True
    
    # Make sure we clip again
    cpu = np.clip(cpu, 5, 100)
    
    df = pd.DataFrame({
        'timestamp': timestamps.astype(str),
        'cpu_utilization': cpu,
        'is_true_anomaly': is_true_anomaly
    })
    
    df.to_csv(output_path, index=False)
    print(f"Generated DevOps Time-Series dataset: {output_path} ({len(df)} samples)")


def generate_sensor_data(output_path='engine_sensors.csv', n_ticks=1200, random_state=42):
    """
    Generates multi-sensor telemetry data (vibration, temperature, pressure, rpm).
    Normal data exhibits correlations (vibration & temp are driven by RPM).
    Anomalies represent sensor failures or mechanical decoupling.
    """
    np.random.seed(random_state)
    
    # 1. Normal RPM cycles (continuous random walk or periodic shifts)
    time = np.linspace(0, 20 * np.pi, n_ticks)
    rpm = 3000 + 1500 * np.sin(time / 2) + 500 * np.cos(time / 5) + np.random.normal(0, 50, n_ticks)
    rpm = np.clip(rpm, 1000, 6000)
    
    # 2. Correlated normal metrics
    # Vibration: linearly correlated with RPM + noise
    vibration = 0.05 * rpm + 20 + np.random.normal(0, 15, n_ticks)
    # Temperature: lags RPM (moving average of RPM) + heat build up
    temp = 50 + 0.01 * pd.Series(rpm).rolling(window=15, min_periods=1).mean().values + np.random.normal(0, 1.5, n_ticks)
    # Pressure: inversely related to temperature
    pressure = 80 - 0.2 * (temp - 50) + np.random.normal(0, 1, n_ticks)
    
    is_true_anomaly = np.zeros(n_ticks, dtype=bool)
    
    # 3. Inject Anomalies
    # Anomaly 1: Vibration spike (bearing failure) on Day 4 (tick 300-340)
    vibration[300:340] += 250.0  # Massive spike without RPM change
    is_true_anomaly[300:340] = True
    
    # Anomaly 2: Cooling failure (temp drifts up while RPM decreases) at tick 850-900
    temp[850:900] += np.linspace(5, 30, 50)
    pressure[850:900] -= np.linspace(1, 10, 50)
    is_true_anomaly[850:900] = True
    
    df = pd.DataFrame({
        'tick': np.arange(1, n_ticks + 1),
        'rpm': rpm,
        'vibration': vibration,
        'temperature': temp,
        'pressure': pressure,
        'is_true_anomaly': is_true_anomaly
    })
    
    df.to_csv(output_path, index=False)
    print(f"Generated IoT Sensor dataset: {output_path} ({len(df)} samples)")


def generate_cybersecurity_data(output_path='cybersecurity_data.csv',
                                n_samples=1200, n_anomalies=60, random_state=42):
    """
    Simulates network connection logs with realistic normal behaviour.
    Anomalies represent port scans, DDoS bursts, and data exfiltration attempts.
    Features: packets_per_sec, bytes_transferred, failed_logins, connection_duration,
              unique_src_ips, port_scan_count, protocol_type, hour_of_day.
    """
    np.random.seed(random_state)
    n = n_samples

    # Normal network traffic
    packets_per_sec    = np.random.lognormal(mean=3.0, sigma=0.5, size=n)      # ~20 pps normal
    bytes_transferred  = np.random.lognormal(mean=8.0, sigma=1.0, size=n)      # ~3KB normal
    failed_logins      = np.random.poisson(lam=0.5, size=n).astype(float)      # rarely fail
    connection_duration= np.random.exponential(scale=30, size=n)               # avg 30s
    unique_src_ips     = np.random.poisson(lam=3, size=n).astype(float)        # ~3 IPs per window
    port_scan_count    = np.random.poisson(lam=0.2, size=n).astype(float)      # near zero
    hour_of_day        = np.random.randint(0, 24, size=n).astype(float)
    protocol           = np.random.choice(['TCP', 'UDP', 'ICMP'], size=n, p=[0.7, 0.2, 0.1])

    # Inject anomalies
    anomaly_types = np.random.choice(
        ['port_scan', 'ddos', 'exfiltration', 'brute_force'],
        size=n_anomalies, p=[0.3, 0.25, 0.25, 0.2]
    )
    a_packets   = np.where(anomaly_types == 'ddos',
                           np.random.uniform(5000, 20000, n_anomalies),        # DDoS: massive pps
                           np.random.lognormal(3.0, 0.5, n_anomalies))
    a_bytes     = np.where(anomaly_types == 'exfiltration',
                           np.random.uniform(1e7, 1e9, n_anomalies),           # Exfil: huge bytes
                           np.random.lognormal(8.0, 1.0, n_anomalies))
    a_failed    = np.where(anomaly_types == 'brute_force',
                           np.random.randint(50, 200, n_anomalies).astype(float),
                           np.zeros(n_anomalies))
    a_duration  = np.random.exponential(scale=5, size=n_anomalies)            # short, rapid
    a_ips       = np.where(anomaly_types == 'ddos',
                           np.random.randint(100, 5000, n_anomalies).astype(float),
                           np.random.poisson(3, n_anomalies).astype(float))
    a_ports     = np.where(anomaly_types == 'port_scan',
                           np.random.randint(500, 65535, n_anomalies).astype(float),
                           np.zeros(n_anomalies))
    a_hour      = np.random.randint(0, 24, size=n_anomalies).astype(float)
    a_protocol  = np.random.choice(['TCP', 'UDP', 'ICMP'], size=n_anomalies, p=[0.4, 0.3, 0.3])

    ids = [f"CONN{i:05d}" for i in range(1, n + n_anomalies + 1)]
    df = pd.DataFrame({
        'connection_id':      ids,
        'packets_per_sec':    np.concatenate([packets_per_sec, a_packets]),
        'bytes_transferred':  np.concatenate([bytes_transferred, a_bytes]),
        'failed_logins':      np.concatenate([failed_logins, a_failed]),
        'connection_duration':np.concatenate([connection_duration, a_duration]),
        'unique_src_ips':     np.concatenate([unique_src_ips, a_ips]),
        'port_scan_count':    np.concatenate([port_scan_count, a_ports]),
        'hour_of_day':        np.concatenate([hour_of_day, a_hour]),
        'protocol_type':      np.concatenate([protocol, a_protocol]),
        'is_true_anomaly':    [False]*n + [True]*n_anomalies
    })
    df = df.sample(frac=1, random_state=random_state).reset_index(drop=True)
    df.to_csv(output_path, index=False)
    print(f"Generated Cybersecurity dataset: {output_path} ({len(df)} samples, {n_anomalies} anomalies)")


def generate_ecommerce_data(output_path='ecommerce_data.csv',
                            n_samples=1100, n_anomalies=66, random_state=42):
    """
    Simulates user session activity on an e-commerce platform.
    Anomalies represent bot traffic, fake review farms, and checkout fraud.
    Features: session_duration, pages_viewed, cart_value, click_rate,
              checkout_attempts, add_to_cart_ratio, review_count, return_rate.
    """
    np.random.seed(random_state)
    n = n_samples

    # Normal sessions
    session_duration    = np.random.lognormal(mean=4.5, sigma=0.8, size=n)     # ~90s avg
    pages_viewed        = np.random.poisson(lam=6, size=n).astype(float)
    cart_value          = np.random.lognormal(mean=4.0, sigma=0.9, size=n)     # ~$55
    click_rate          = np.random.beta(2, 5, size=n)                         # 0.1–0.5
    checkout_attempts   = np.random.poisson(lam=1.2, size=n).astype(float)
    add_to_cart_ratio   = np.random.beta(3, 7, size=n)
    review_count        = np.random.poisson(lam=0.3, size=n).astype(float)
    return_rate         = np.random.beta(1, 10, size=n)
    device_type         = np.random.choice(['mobile', 'desktop', 'tablet'], n, p=[0.6, 0.3, 0.1])

    # Inject anomalies (bots, fraud, review farms)
    anomaly_types = np.random.choice(
        ['bot', 'checkout_fraud', 'review_farm'],
        size=n_anomalies, p=[0.4, 0.35, 0.25]
    )
    a_duration  = np.where(anomaly_types == 'bot',
                           np.random.uniform(1, 5, n_anomalies),               # bots: instant
                           np.random.lognormal(4.5, 0.8, n_anomalies))
    a_pages     = np.where(anomaly_types == 'bot',
                           np.random.randint(50, 500, n_anomalies).astype(float),
                           np.random.poisson(6, n_anomalies).astype(float))
    a_cart      = np.where(anomaly_types == 'checkout_fraud',
                           np.random.uniform(5000, 50000, n_anomalies),        # huge cart
                           np.random.lognormal(4.0, 0.9, n_anomalies))
    a_click     = np.where(anomaly_types == 'bot',
                           np.random.uniform(0.95, 1.0, n_anomalies),          # near-perfect clicks
                           np.random.beta(2, 5, n_anomalies))
    a_checkout  = np.where(anomaly_types == 'checkout_fraud',
                           np.random.randint(10, 50, n_anomalies).astype(float),
                           np.random.poisson(1.2, n_anomalies).astype(float))
    a_atc       = np.random.beta(3, 7, n_anomalies)
    a_reviews   = np.where(anomaly_types == 'review_farm',
                           np.random.randint(20, 100, n_anomalies).astype(float),
                           np.random.poisson(0.3, n_anomalies).astype(float))
    a_return    = np.where(anomaly_types == 'checkout_fraud',
                           np.random.uniform(0.8, 1.0, n_anomalies),
                           np.random.beta(1, 10, n_anomalies))
    a_device    = np.random.choice(['mobile', 'desktop', 'tablet'], n_anomalies, p=[0.6, 0.3, 0.1])

    ids = [f"SES{i:05d}" for i in range(1, n + n_anomalies + 1)]
    df = pd.DataFrame({
        'session_id':        ids,
        'session_duration':  np.concatenate([session_duration, a_duration]),
        'pages_viewed':      np.concatenate([pages_viewed, a_pages]),
        'cart_value':        np.concatenate([cart_value, a_cart]),
        'click_rate':        np.concatenate([click_rate, a_click]),
        'checkout_attempts': np.concatenate([checkout_attempts, a_checkout]),
        'add_to_cart_ratio': np.concatenate([add_to_cart_ratio, a_atc]),
        'review_count':      np.concatenate([review_count, a_reviews]),
        'return_rate':       np.concatenate([return_rate, a_return]),
        'device_type':       np.concatenate([device_type, a_device]),
        'is_true_anomaly':   [False]*n + [True]*n_anomalies
    })
    df = df.sample(frac=1, random_state=random_state).reset_index(drop=True)
    df.to_csv(output_path, index=False)
    print(f"Generated E-Commerce dataset: {output_path} ({len(df)} samples, {n_anomalies} anomalies)")


def generate_healthcare_data(output_path='healthcare_data.csv',
                             n_samples=1000, n_anomalies=50, random_state=42):
    """
    Simulates patient vital sign readings from a hospital monitoring system.
    Anomalies represent critical events: cardiac events, sepsis, respiratory failure.
    Features: heart_rate, systolic_bp, diastolic_bp, temperature,
              spo2, respiratory_rate, glucose_level, age_group.
    """
    np.random.seed(random_state)
    n = n_samples

    # Normal vitals (based on standard clinical ranges)
    heart_rate       = np.random.normal(72, 6, n)                              # 54-90 bpm normal
    systolic_bp      = np.random.normal(120, 8, n)                             # 96-144 mmHg normal
    diastolic_bp     = np.random.normal(80, 5, n)                              # 65-95 mmHg normal
    temperature      = np.random.normal(36.8, 0.2, n)                          # 36.2-37.4 Celsius normal
    spo2             = np.clip(np.random.normal(98.5, 0.5, n), 96, 100)        # 96-100% normal
    respiratory_rate = np.random.normal(15, 1.5, n)                            # 10-19 /min normal
    glucose_level    = np.random.normal(90, 10, n)                             # 60-120 mg/dL normal
    age_group        = np.random.choice(['adult', 'elderly', 'pediatric'], n, p=[0.6, 0.3, 0.1])

    # Inject anomalies representing clinical emergencies
    anomaly_types = np.random.choice(
        ['cardiac', 'sepsis', 'respiratory_failure', 'hypoglycemia'],
        size=n_anomalies, p=[0.3, 0.25, 0.25, 0.2]
    )
    a_hr   = np.where(anomaly_types == 'cardiac',
                      np.random.uniform(150, 220, n_anomalies),                # severe tachycardia
                      np.random.normal(72, 6, n_anomalies))
    a_sbp  = np.where(anomaly_types == 'sepsis',
                      np.random.uniform(55, 80, n_anomalies),                  # severe hypotension
                      np.where(anomaly_types == 'cardiac',
                               np.random.uniform(180, 240, n_anomalies),       # severe hypertension
                               np.random.normal(120, 8, n_anomalies)))
    a_dbp  = np.random.normal(80, 5, n_anomalies)
    a_temp = np.where(anomaly_types == 'sepsis',
                      np.random.uniform(39.5, 42.0, n_anomalies),              # critical fever
                      np.where(anomaly_types == 'hypoglycemia',
                               np.random.uniform(34.0, 35.5, n_anomalies),     # hypothermia
                               np.random.normal(36.8, 0.2, n_anomalies)))
    a_spo2 = np.where(anomaly_types == 'respiratory_failure',
                      np.random.uniform(65, 85, n_anomalies),                  # critical hypoxia
                      np.clip(np.random.normal(98.5, 0.5, n_anomalies), 96, 100))
    a_rr   = np.where(anomaly_types == 'respiratory_failure',
                      np.random.uniform(28, 45, n_anomalies),                  # severe tachypnea
                      np.random.normal(15, 1.5, n_anomalies))
    a_gluc = np.where(anomaly_types == 'hypoglycemia',
                      np.random.uniform(20, 45, n_anomalies),                  # severe hypoglycemia
                      np.random.normal(90, 10, n_anomalies))
    a_age  = np.random.choice(['adult', 'elderly', 'pediatric'], n_anomalies, p=[0.6, 0.3, 0.1])

    ids = [f"PAT{i:05d}" for i in range(1, n + n_anomalies + 1)]
    df = pd.DataFrame({
        'patient_id':       ids,
        'heart_rate':       np.concatenate([heart_rate, a_hr]),
        'systolic_bp':      np.concatenate([systolic_bp, a_sbp]),
        'diastolic_bp':     np.concatenate([diastolic_bp, a_dbp]),
        'temperature':      np.concatenate([temperature, a_temp]),
        'spo2':             np.concatenate([spo2, a_spo2]),
        'respiratory_rate': np.concatenate([respiratory_rate, a_rr]),
        'glucose_level':    np.concatenate([glucose_level, a_gluc]),
        'age_group':        np.concatenate([age_group, a_age]),
        'is_true_anomaly':  [False]*n + [True]*n_anomalies
    })
    
    # Feature Engineering: Clinical Alarm Flags
    df['hr_alarm'] = ((df['heart_rate'] > 100) | (df['heart_rate'] < 50)).astype(float)
    df['bp_alarm'] = ((df['systolic_bp'] > 150) | (df['systolic_bp'] < 90)).astype(float)
    df['temp_alarm'] = ((df['temperature'] > 38.5) | (df['temperature'] < 36.0)).astype(float)
    df['spo2_alarm'] = (df['spo2'] < 92.0).astype(float)
    df['rr_alarm'] = ((df['respiratory_rate'] > 22) | (df['respiratory_rate'] < 10)).astype(float)
    df['gluc_alarm'] = ((df['glucose_level'] > 140) | (df['glucose_level'] < 50)).astype(float)
    
    # Total alarms as a feature
    df['total_clinical_alarms'] = (
        df['hr_alarm'] + df['bp_alarm'] + df['temp_alarm'] + 
        df['spo2_alarm'] + df['rr_alarm'] + df['gluc_alarm']
    )

    df = df.sample(frac=1, random_state=random_state).reset_index(drop=True)
    df.to_csv(output_path, index=False)
    print(f"Generated Healthcare dataset: {output_path} ({len(df)} samples, {n_anomalies} anomalies)")


def generate_supplychain_data(output_path='supplychain_data.csv',
                              n_samples=1000, n_anomalies=50, random_state=42):
    """
    Simulates supply chain order and inventory records.
    Anomalies represent demand spikes, supplier failures, and logistics disruptions.
    Features: demand_quantity, inventory_level, lead_time_days, order_value,
              supplier_reliability, days_in_transit, stockout_flag, region.
    """
    np.random.seed(random_state)
    n = n_samples

    # Normal supply chain operations
    demand_quantity     = np.random.lognormal(mean=4.5, sigma=0.6, size=n)     # ~90 units
    inventory_level     = np.random.lognormal(mean=5.5, sigma=0.5, size=n)     # ~250 units
    lead_time_days      = np.random.normal(7, 2, n)                            # 5-9 days avg
    order_value         = demand_quantity * np.random.uniform(10, 50, n)       # unit price
    supplier_reliability= np.random.beta(8, 2, n)                              # 0.7-1.0 normal
    days_in_transit     = np.random.normal(3, 1, n)                            # 1-5 days
    stockout_flag       = (inventory_level < demand_quantity * 0.2).astype(float)
    region              = np.random.choice(['North', 'South', 'East', 'West', 'Central'],
                                           n, p=[0.25, 0.2, 0.2, 0.2, 0.15])

    # Inject anomalies: demand spikes, supplier failures, logistics disruptions
    anomaly_types = np.random.choice(
        ['demand_spike', 'supplier_failure', 'logistics_disruption', 'inventory_fraud'],
        size=n_anomalies, p=[0.35, 0.25, 0.25, 0.15]
    )
    a_demand    = np.where(anomaly_types == 'demand_spike',
                           np.random.uniform(2000, 10000, n_anomalies),        # 20x normal
                           np.random.lognormal(4.5, 0.6, n_anomalies))
    a_inventory = np.where(anomaly_types == 'inventory_fraud',
                           np.random.uniform(1, 10, n_anomalies),              # near-zero
                           np.random.lognormal(5.5, 0.5, n_anomalies))
    a_lead      = np.where(anomaly_types == 'supplier_failure',
                           np.random.uniform(30, 90, n_anomalies),             # months delay
                           np.random.normal(7, 2, n_anomalies))
    a_value     = a_demand * np.random.uniform(10, 50, n_anomalies)
    a_reliability= np.where(anomaly_types == 'supplier_failure',
                            np.random.uniform(0.0, 0.2, n_anomalies),         # very unreliable
                            np.random.beta(8, 2, n_anomalies))
    a_transit   = np.where(anomaly_types == 'logistics_disruption',
                           np.random.uniform(20, 60, n_anomalies),             # weeks stuck
                           np.random.normal(3, 1, n_anomalies))
    a_stockout  = np.ones(n_anomalies)                                         # always stockout
    a_region    = np.random.choice(['North','South','East','West','Central'],
                                   n_anomalies, p=[0.25,0.2,0.2,0.2,0.15])

    ids = [f"ORD{i:05d}" for i in range(1, n + n_anomalies + 1)]
    df = pd.DataFrame({
        'order_id':            ids,
        'demand_quantity':     np.concatenate([demand_quantity, a_demand]),
        'inventory_level':     np.concatenate([inventory_level, a_inventory]),
        'lead_time_days':      np.concatenate([lead_time_days, a_lead]),
        'order_value':         np.concatenate([order_value, a_value]),
        'supplier_reliability':np.concatenate([supplier_reliability, a_reliability]),
        'days_in_transit':     np.concatenate([days_in_transit, a_transit]),
        'stockout_flag':       np.concatenate([stockout_flag, a_stockout]),
        'region':              np.concatenate([region, a_region]),
        'is_true_anomaly':     [False]*n + [True]*n_anomalies
    })
    df = df.sample(frac=1, random_state=random_state).reset_index(drop=True)
    df.to_csv(output_path, index=False)
    print(f"Generated Supply Chain dataset: {output_path} ({len(df)} samples, {n_anomalies} anomalies)")


if __name__ == '__main__':
    print("Generating all 7 domain datasets...\n")
    generate_tabular_data()
    generate_time_series_data()
    generate_sensor_data()
    generate_cybersecurity_data()
    generate_ecommerce_data()
    generate_healthcare_data()
    generate_supplychain_data()
    print("\nAll datasets generated successfully.")
