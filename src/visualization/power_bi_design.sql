-- ============================================================================
-- SuperFresh Power BI Data Structure
-- Optimized schema for decision-making dashboard
-- ============================================================================

-- 1. Fact Table: Sales Facts (Aggregated for performance)
CREATE TABLE IF NOT EXISTS fact_sales_daily (
    sale_id BIGINT PRIMARY KEY,
    store_id INTEGER,
    product_id INTEGER,
    date_id INTEGER,
    sales_quantity INTEGER,
    total_revenue DECIMAL(10,2),
    customer_count INTEGER,
    promotion_flag BOOLEAN,
    forecasted_sales DECIMAL(10,2),
    forecast_error DECIMAL(10,2),
    created_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- 2. Dimension Tables
CREATE TABLE IF NOT EXISTS dim_date (
    date_id INTEGER PRIMARY KEY,
    full_date DATE,
    year INTEGER,
    quarter INTEGER,
    month INTEGER,
    month_name VARCHAR(20),
    day_of_month INTEGER,
    day_of_week INTEGER,
    day_name VARCHAR(20),
    week_of_year INTEGER,
    is_weekend BOOLEAN,
    is_holiday BOOLEAN,
    holiday_name VARCHAR(100)
);

CREATE TABLE IF NOT EXISTS dim_product (
    product_id INTEGER PRIMARY KEY,
    product_name VARCHAR(200),
    category VARCHAR(100),
    subcategory VARCHAR(100),
    brand VARCHAR(100),
    unit_price DECIMAL(10,2),
    cost_price DECIMAL(10,2),
    margin_percentage DECIMAL(5,2),
    seasonality_factor DECIMAL(5,2)
);

CREATE TABLE IF NOT EXISTS dim_store (
    store_id INTEGER PRIMARY KEY,
    store_name VARCHAR(100),
    region VARCHAR(50),
    city VARCHAR(100),
    store_type VARCHAR(50),
    size_sqft INTEGER,
    opening_date DATE
);

-- 3. Inventory Fact Table
CREATE TABLE IF NOT EXISTS fact_inventory_daily (
    inventory_id BIGINT PRIMARY KEY,
    store_id INTEGER,
    product_id INTEGER,
    date_id INTEGER,
    opening_stock INTEGER,
    closing_stock INTEGER,
    received_quantity INTEGER,
    sold_quantity INTEGER,
    stockout_flag BOOLEAN,
    days_of_inventory DECIMAL(10,2),
    reorder_status VARCHAR(20)
);

-- 4. Forecasting Results Table
CREATE TABLE IF NOT EXISTS fact_forecasts (
    forecast_id BIGINT PRIMARY KEY,
    store_id INTEGER,
    product_id INTEGER,
    forecast_date DATE,
    forecast_horizon_days INTEGER,
    predicted_sales DECIMAL(10,2),
    lower_bound_95 DECIMAL(10,2),
    upper_bound_95 DECIMAL(10,2),
    model_version VARCHAR(50),
    prediction_timestamp TIMESTAMP
);

-- 5. Stock Recommendations Table
CREATE TABLE IF NOT EXISTS fact_recommendations (
    recommendation_id BIGINT PRIMARY KEY,
    store_id INTEGER,
    product_id INTEGER,
    recommendation_date DATE,
    current_stock INTEGER,
    recommended_order_quantity INTEGER,
    reorder_point INTEGER,
    safety_stock INTEGER,
    risk_level VARCHAR(20),
    is_executed BOOLEAN DEFAULT FALSE
);

-- 6. Aggregated Views for Power BI Performance

-- Daily Sales Summary View
CREATE OR REPLACE VIEW vw_daily_sales_summary AS
SELECT 
    d.year,
    d.month,
    d.month_name,
    d.day_of_week,
    d.day_name,
    s.region,
    s.city,
    p.category,
    p.subcategory,
    COUNT(DISTINCT f.sale_id) as transaction_count,
    SUM(f.sales_quantity) as total_units_sold,
    SUM(f.total_revenue) as total_revenue,
    AVG(f.total_revenue / NULLIF(f.sales_quantity, 0)) as avg_unit_price,
    SUM(f.customer_count) as total_customers,
    SUM(f.sales_quantity) / NULLIF(SUM(f.customer_count), 0) as units_per_customer
FROM fact_sales_daily f
JOIN dim_date d ON f.date_id = d.date_id
JOIN dim_store s ON f.store_id = s.store_id
JOIN dim_product p ON f.product_id = p.product_id
GROUP BY 1,2,3,4,5,6,7,8,9;

-- Inventory Health Dashboard View
CREATE OR REPLACE VIEW vw_inventory_health AS
SELECT 
    d.full_date,
    s.store_name,
    p.product_name,
    i.opening_stock,
    i.closing_stock,
    i.received_quantity,
    i.sold_quantity,
    i.days_of_inventory,
    i.stockout_flag,
    i.reorder_status,
    CASE 
        WHEN i.days_of_inventory < 3 THEN 'Critical'
        WHEN i.days_of_inventory < 7 THEN 'Low'
        WHEN i.days_of_inventory < 14 THEN 'Optimal'
        WHEN i.days_of_inventory < 30 THEN 'High'
        ELSE 'Excess'
    END as inventory_status
FROM fact_inventory_daily i
JOIN dim_date d ON i.date_id = d.date_id
JOIN dim_store s ON i.store_id = s.store_id
JOIN dim_product p ON i.product_id = p.product_id;

-- Forecast Accuracy Dashboard
CREATE OR REPLACE VIEW vw_forecast_accuracy AS
SELECT 
    d.year,
    d.month,
    p.category,
    s.region,
    AVG(ABS(f.sales_quantity - f.forecasted_sales) / NULLIF(f.sales_quantity, 0)) * 100 as mape,
    AVG(ABS(f.sales_quantity - f.forecasted_sales)) as mae,
    CORR(f.sales_quantity, f.forecasted_sales) as correlation,
    COUNT(*) as forecast_count
FROM fact_sales_daily f
JOIN dim_date d ON f.date_id = d.date_id
JOIN dim_product p ON f.product_id = p.product_id
JOIN dim_store s ON f.store_id = s.store_id
WHERE f.forecasted_sales IS NOT NULL
GROUP BY 1,2,3,4;

-- Top Recommendations (For Actionable Insights)
CREATE OR REPLACE VIEW vw_pending_recommendations AS
SELECT 
    r.recommendation_date,
    s.store_name,
    p.product_name,
    r.current_stock,
    r.recommended_order_quantity,
    r.reorder_point,
    r.safety_stock,
    r.risk_level,
    DATEDIFF('day', r.recommendation_date, CURRENT_DATE) as days_pending
FROM fact_recommendations r
JOIN dim_store s ON r.store_id = s.store_id
JOIN dim_product p ON r.product_id = p.product_id
WHERE r.is_executed = FALSE 
  AND r.risk_level IN ('CRITICAL', 'HIGH')
ORDER BY r.risk_level, days_pending DESC;

-- ============================================================================
-- Power BI Measures (DAX equivalents for reference)
-- ============================================================================

/*
-- Total Sales = SUM(fact_sales_daily[total_revenue])
-- Total Units = SUM(fact_sales_daily[sales_quantity])
-- Avg Daily Sales = AVERAGE(fact_sales_daily[sales_quantity])
-- Forecast Accuracy = 1 - [MAPE]
-- Stock Turnover = SUM(fact_inventory_daily[sold_quantity]) / AVG(fact_inventory_daily[closing_stock])
-- Days of Inventory = AVERAGE(fact_inventory_daily[days_of_inventory])
-- Stockout Rate = COUNTROWS(FILTER(fact_inventory_daily, stockout_flag = TRUE)) / COUNTROWS(fact_inventory_daily)
-- Reorder Alert = IF([Days of Inventory] < 3, "URGENT", "OK")
-- Sales MTD = TOTALMTD(SUM(fact_sales_daily[total_revenue]), dim_date[full_date])
-- Sales YoY Growth = ([Sales Current Year] - [Sales Previous Year]) / [Sales Previous Year]
*/

-- ============================================================================
-- Refresh Strategy
-- ============================================================================
-- Incremental refresh every 1 hour
-- Full refresh daily at 2 AM
-- Historical data retention: 3 years
-- Partition by date_id for performance