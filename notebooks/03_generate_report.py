# Databricks notebook source

# ======================================================================================
# EcoDrive — Fase 2
# Relatório SQL de KPIs operacionais da frota
# ======================================================================================

from pyspark.sql import functions as F

gold_table = "ecodrive_lakehouse.`03_silver`.gold_fleet_kpi_daily"

df = spark.table(gold_table)

display(df.orderBy(F.col("event_date").desc()).limit(20))

summary_df = (
    df.agg(
        F.count("*").alias("dias_monitorados"),
        F.avg("fleet_avg_battery_level").alias("media_bateria_frota"),
        F.avg("fleet_avg_temperature").alias("media_temperatura_frota"),
        F.sum("fleet_low_battery_events").alias("total_eventos_bateria_baixa"),
        F.sum("fleet_high_temperature_events").alias("total_eventos_temperatura_alta"),
        F.sum("fleet_dangerous_state_events").alias("total_eventos_estado_perigoso"),
        F.sum("fleet_operational_alerts").alias("total_alertas_operacionais")
    )
)

display(summary_df)

print("Relatório executivo gerado com sucesso.")