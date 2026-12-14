Place CPCB India Hourly Air Quality CSV or Parquet files in this directory to enable Full-Dataset Mode.

Supported columns (automatically normalized):
- Timestamp / Datetime / Date / From Date
- State, City, Station, Latitude, Longitude (City/State/Lat/Lon auto-inferred for major Indian cities if omitted)
- PM2.5 (or PM2_5), PM10, NO, NO2, NOx, NH3, CO, SO2, O3, Benzene, Toluene, Xylene
- Temperature (or Temp/AT), Humidity (or RH), Wind_Speed (or WS), Rainfall (or RF)
- AQI (automatically computed using official CPCB NAQI sub-index breakpoints if omitted)

See DATA_DOWNLOAD.md in the project root for download links and step-by-step instructions.
