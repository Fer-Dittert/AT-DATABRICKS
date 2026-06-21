import dlt
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType, IntegerType, TimestampType, DateType, StringType


@dlt.table(
    name="bronze_driver_raw_dlt",
    comment="Leitura incremental da tabela Bronze de motoristas da EcoDrive."
)
def bronze_driver_raw_dlt():
    return (
        spark.readStream
            .table("ecodrive_lakehouse.`02_bronze`.driver_svt_csv_bronze")
    )


@dlt.table(
    name="bronze_telemetry_raw_dlt",
    comment="Leitura incremental da tabela Bronze de telemetria da EcoDrive."
)
def bronze_telemetry_raw_dlt():
    return (
        spark.readStream
            .table("ecodrive_lakehouse.`02_bronze`.driver_svt_telemetry_bronze")
    )


@dlt.table(
    name="silver_driver_events",
    comment="Eventos de motoristas limpos e padronizados a partir da Bronze CSV."
)
@dlt.expect_or_drop("driver_id_obrigatorio", "driver_id IS NOT NULL")
@dlt.expect_or_drop("event_timestamp_obrigatorio", "event_timestamp IS NOT NULL")
def silver_driver_events():
    df = dlt.read_stream("bronze_driver_raw_dlt")

    return (
        df
        .select(
            F.col("driver_id").cast(StringType()).alias("driver_id"),
            F.col("event_timestamp").cast(TimestampType()).alias("event_timestamp"),
            F.col("trip_start_timestamp").cast(TimestampType()).alias("trip_start_timestamp"),
            F.col("speed_raw").cast(DoubleType()).alias("speed_kmh_csv"),
            F.col("gforce").cast(DoubleType()).alias("gforce"),
            F.col("light_level").cast(IntegerType()).alias("light_level"),
            F.col("fatigue_index").cast(DoubleType()).alias("fatigue_index"),
            F.col("dangerous_state").cast(StringType()).alias("dangerous_state"),
            F.col("head_pose").cast(StringType()).alias("head_pose"),
            F.col("mouth_open_ratio").cast(DoubleType()).alias("mouth_open_ratio"),
            F.col("heart_rate").cast(DoubleType()).alias("heart_rate"),
            F.col("device_info").cast(StringType()).alias("device_info"),
            F.col("ingestion_date").cast(DateType()).alias("ingestion_date"),
            F.col("load_timestamp").cast(TimestampType()).alias("load_timestamp"),
            F.col("source_layer").cast(StringType()).alias("source_layer")
        )
        .withColumn("speed_kmh_csv", F.when(F.col("speed_kmh_csv") < 0, None).otherwise(F.col("speed_kmh_csv")))
        .withColumn("fatigue_index", F.coalesce(F.col("fatigue_index"), F.lit(0.0)))
        .withColumn("mouth_open_ratio", F.coalesce(F.col("mouth_open_ratio"), F.lit(0.0)))
        .withColumn("heart_rate", F.coalesce(F.col("heart_rate"), F.lit(0.0)))
        .withColumn("silver_load_timestamp", F.current_timestamp())
    )


def telemetry_clean_base():
    df = dlt.read_stream("bronze_telemetry_raw_dlt")

    return (
        df
        .select(
            F.col("driver_id").cast(StringType()).alias("driver_id"),
            F.col("vehicle_id").cast(StringType()).alias("vehicle_id"),
            F.col("timestamp").cast(TimestampType()).alias("event_timestamp"),
            F.col("trip_start_timestamp").cast(TimestampType()).alias("trip_start_timestamp"),
            F.col("speed_kmh").cast(DoubleType()).alias("speed_kmh"),
            F.col("gforce").cast(DoubleType()).alias("gforce"),
            F.col("light_level").cast(IntegerType()).alias("light_level"),
            F.col("fatigue_index").cast(DoubleType()).alias("fatigue_index"),
            F.col("dangerous_state").cast(StringType()).alias("dangerous_state"),
            F.col("latitude").cast(DoubleType()).alias("latitude"),
            F.col("longitude").cast(DoubleType()).alias("longitude"),
            F.col("battery_level").cast(DoubleType()).alias("battery_level"),
            F.col("temperature").cast(DoubleType()).alias("temperature"),
            F.col("ingestion_date").cast(DateType()).alias("ingestion_date"),
            F.col("load_timestamp").cast(TimestampType()).alias("load_timestamp"),
            F.col("source_layer").cast(StringType()).alias("source_layer")
        )
        .withColumn("fatigue_index", F.coalesce(F.col("fatigue_index"), F.lit(0.0)))
        .withColumn("gforce", F.coalesce(F.col("gforce"), F.lit(0.0)))
        .withColumn("silver_load_timestamp", F.current_timestamp())
    )


def telemetry_quality_condition():
    return (
        (F.col("driver_id").isNotNull()) &
        (F.col("vehicle_id").isNotNull()) &
        (F.col("event_timestamp").isNotNull()) &
        (F.col("speed_kmh") >= 0) &
        (F.col("battery_level").between(0, 100)) &
        (F.col("temperature").between(-30, 120)) &
        (F.col("latitude").between(-90, 90)) &
        (F.col("longitude").between(-180, 180))
    )


@dlt.table(
    name="silver_telemetry_valid",
    comment="Telemetria limpa e validada para análises, ML e agregações Gold."
)
@dlt.expect_or_drop("driver_id_obrigatorio", "driver_id IS NOT NULL")
@dlt.expect_or_drop("vehicle_id_obrigatorio", "vehicle_id IS NOT NULL")
@dlt.expect_or_drop("timestamp_obrigatorio", "event_timestamp IS NOT NULL")
@dlt.expect_or_drop("velocidade_nao_negativa", "speed_kmh >= 0")
@dlt.expect_or_drop("bateria_entre_0_e_100", "battery_level BETWEEN 0 AND 100")
@dlt.expect_or_drop("temperatura_faixa_operacional", "temperature BETWEEN -30 AND 120")
@dlt.expect_or_drop("latitude_valida", "latitude BETWEEN -90 AND 90")
@dlt.expect_or_drop("longitude_valida", "longitude BETWEEN -180 AND 180")
def silver_telemetry_valid():
    return telemetry_clean_base().filter(telemetry_quality_condition())


@dlt.table(
    name="quarantine_telemetry_invalid",
    comment="Registros de telemetria que falharam nas regras de qualidade do DLT."
)
def quarantine_telemetry_invalid():
    df = telemetry_clean_base()

    return (
        df
        .filter(~telemetry_quality_condition())
        .withColumn(
            "quarantine_reason",
            F.concat_ws(
                "; ",
                F.when(F.col("driver_id").isNull(), F.lit("driver_id nulo")),
                F.when(F.col("vehicle_id").isNull(), F.lit("vehicle_id nulo")),
                F.when(F.col("event_timestamp").isNull(), F.lit("timestamp nulo")),
                F.when(F.col("speed_kmh") < 0, F.lit("velocidade negativa")),
                F.when(~F.col("battery_level").between(0, 100), F.lit("bateria fora de 0 a 100")),
                F.when(~F.col("temperature").between(-30, 120), F.lit("temperatura fora da faixa esperada")),
                F.when(~F.col("latitude").between(-90, 90), F.lit("latitude inválida")),
                F.when(~F.col("longitude").between(-180, 180), F.lit("longitude inválida"))
            )
        )
        .withColumn("quarantine_load_timestamp", F.current_timestamp())
    )


@dlt.table(
    name="silver_vehicle_status_cdc",
    comment="Fluxo de mudanças de status dos veículos derivado da telemetria para demonstrar CDC."
)
def silver_vehicle_status_cdc():
    return (
        dlt.read_stream("silver_telemetry_valid")
        .select(
            "vehicle_id",
            "event_timestamp",
            "battery_level",
            "temperature",
            F.when(F.col("battery_level") < 20, F.lit("MAINTENANCE_REQUIRED"))
             .when(F.col("temperature") > 90, F.lit("ATTENTION_REQUIRED"))
             .otherwise(F.lit("ACTIVE"))
             .alias("vehicle_status"),
            F.lit("UPSERT").alias("operation")
        )
    )


# Tabela de destino que receberá as mudanças aplicadas por CDC.
dlt.create_streaming_table(
    name="silver_vehicle_status_current",
    comment="Último status conhecido de cada veículo, mantido por APPLY CHANGES INTO."
)


# Aplicação de mudanças usando chave de negócio e coluna de sequência temporal.
dlt.apply_changes(
    target="silver_vehicle_status_current",
    source="silver_vehicle_status_cdc",
    keys=["vehicle_id"],
    sequence_by=F.col("event_timestamp"),
    apply_as_deletes=F.expr("operation = 'DELETE'"),
    except_column_list=["operation"],
    stored_as_scd_type=1
)


@dlt.table(
    name="gold_vehicle_health_daily",
    comment="Indicadores diários de saúde operacional por veículo."
)
def gold_vehicle_health_daily():
    return (
        dlt.read("silver_telemetry_valid")
        .withColumn("event_date", F.to_date("event_timestamp"))
        .groupBy("event_date", "vehicle_id")
        .agg(
            F.count("*").alias("total_events"),
            F.avg("speed_kmh").alias("avg_speed_kmh"),
            F.max("speed_kmh").alias("max_speed_kmh"),
            F.avg("battery_level").alias("avg_battery_level"),
            F.min("battery_level").alias("min_battery_level"),
            F.avg("temperature").alias("avg_temperature"),
            F.max("temperature").alias("max_temperature"),
            F.avg("gforce").alias("avg_gforce"),
            F.sum(F.when(F.col("battery_level") < 20, 1).otherwise(0)).alias("low_battery_events"),
            F.sum(F.when(F.col("temperature") > 90, 1).otherwise(0)).alias("high_temperature_events"),
            F.sum(F.when(F.col("dangerous_state").isNotNull(), 1).otherwise(0)).alias("dangerous_state_events")
        )
        .withColumn(
            "maintenance_risk_score",
            F.round(
                (F.col("low_battery_events") * 0.4) +
                (F.col("high_temperature_events") * 0.4) +
                (F.col("dangerous_state_events") * 0.2),
                2
            )
        )
        .withColumn("gold_load_timestamp", F.current_timestamp())
    )


@dlt.table(
    name="gold_driver_risk_daily",
    comment="Indicadores diários de comportamento e risco por motorista."
)
def gold_driver_risk_daily():
    return (
        dlt.read("silver_telemetry_valid")
        .withColumn("event_date", F.to_date("event_timestamp"))
        .groupBy("event_date", "driver_id")
        .agg(
            F.count("*").alias("total_events"),
            F.avg("speed_kmh").alias("avg_speed_kmh"),
            F.max("speed_kmh").alias("max_speed_kmh"),
            F.avg("gforce").alias("avg_gforce"),
            F.max("gforce").alias("max_gforce"),
            F.avg("fatigue_index").alias("avg_fatigue_index"),
            F.sum(F.when(F.col("speed_kmh") > 100, 1).otherwise(0)).alias("speeding_events"),
            F.sum(F.when(F.col("gforce") > 2.5, 1).otherwise(0)).alias("harsh_event_count"),
            F.sum(F.when(F.col("fatigue_index") > 0.7, 1).otherwise(0)).alias("fatigue_events")
        )
        .withColumn(
            "driver_risk_score",
            F.round(
                (F.col("speeding_events") * 0.35) +
                (F.col("harsh_event_count") * 0.35) +
                (F.col("fatigue_events") * 0.30),
                2
            )
        )
        .withColumn("gold_load_timestamp", F.current_timestamp())
    )


@dlt.table(
    name="gold_fleet_kpi_daily",
    comment="KPIs executivos diários da frota EcoDrive."
)
def gold_fleet_kpi_daily():
    return (
        dlt.read("silver_telemetry_valid")
        .withColumn("event_date", F.to_date("event_timestamp"))
        .groupBy("event_date")
        .agg(
            F.countDistinct("vehicle_id").alias("active_vehicles"),
            F.countDistinct("driver_id").alias("active_drivers"),
            F.count("*").alias("total_telemetry_events"),
            F.avg("battery_level").alias("fleet_avg_battery_level"),
            F.avg("temperature").alias("fleet_avg_temperature"),
            F.sum(F.when(F.col("battery_level") < 20, 1).otherwise(0)).alias("fleet_low_battery_events"),
            F.sum(F.when(F.col("temperature") > 90, 1).otherwise(0)).alias("fleet_high_temperature_events"),
            F.sum(F.when(F.col("dangerous_state").isNotNull(), 1).otherwise(0)).alias("fleet_dangerous_state_events")
        )
        .withColumn(
            "fleet_operational_alerts",
            F.col("fleet_low_battery_events") +
            F.col("fleet_high_temperature_events") +
            F.col("fleet_dangerous_state_events")
        )
        .withColumn("gold_load_timestamp", F.current_timestamp())
    )
