# Databricks notebook source

# ======================================================================================
# EcoDrive — Fase 2
# Notebook de preparação para treinamento de modelo
# ======================================================================================

from pyspark.sql import functions as F

gold_table = "ecodrive_lakehouse.`03_silver`.gold_vehicle_health_daily"

df = spark.table(gold_table)

display(df.limit(10))

# Validação simples para garantir que há dados disponíveis para o processo de ML
total_registros = df.count()

print(f"Total de registros disponíveis para ML: {total_registros}")

if total_registros == 0:
    raise Exception("A tabela Gold não possui registros. O treinamento não deve continuar.")

# Simulação de criação de dataset de features para manutenção preditiva
features_df = (
    df.select(
        "event_date",
        "vehicle_id",
        "avg_speed_kmh",
        "max_speed_kmh",
        "avg_battery_level",
        "min_battery_level",
        "avg_temperature",
        "max_temperature",
        "avg_gforce",
        "low_battery_events",
        "high_temperature_events",
        "dangerous_state_events",
        "maintenance_risk_score"
    )
)

display(features_df.limit(10))

print("Dataset de features preparado com sucesso para etapa posterior de Machine Learning.")