import { useEffect, useState } from "react";
import {
  ResponsiveContainer,
  LineChart,
  Line,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid,
  Legend,
} from "recharts";

const API_BASE = import.meta.env.VITE_API_URL || "http://127.0.0.1:8000";

export default function App() {
  const [forecast, setForecast] = useState(null);
  const [history, setHistory] = useState([]);
  const [limit, setLimit] = useState(120);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    async function load() {
      setLoading(true);
      setError("");
      try {
        const [fRes, hRes] = await Promise.all([
          fetch(`${API_BASE}/forecast/latest`),
          fetch(`${API_BASE}/history?limit=${limit}`),
        ]);
        if (!fRes.ok || !hRes.ok) {
          throw new Error("API returned an error. Is uvicorn running?");
        }
        const fData = await fRes.json();
        const hData = await hRes.json();
        setForecast(fData);
        setHistory(hData.data || []);
      } catch (err) {
        setError(err.message || "Failed to reach FastAPI backend.");
      } finally {
        setLoading(false);
      }
    }
    load();
  }, [limit]);

  return (
    <div style={{ maxWidth: 960, margin: "0 auto", padding: "24px 16px", fontFamily: "system-ui, sans-serif", color: "#1f2937" }}>
      <header style={{ marginBottom: 20 }}>
        <h1 style={{ margin: 0, fontSize: 24 }}>Mandi Price Forecast — Hubli Amaragol APMC</h1>
        <p style={{ margin: "4px 0 0", color: "#6b7280" }}>
          Onion (Puna) · 7-day observed rolling mean baseline (gaps preserved as missing)
        </p>
      </header>

      {error && (
        <div style={{ padding: 12, background: "#fee2e2", color: "#991b1b", borderRadius: 8, marginBottom: 16 }}>
          {error}
        </div>
      )}

      {forecast?.stale_data_warning && (
        <div style={{ padding: 12, background: "#fef3c7", color: "#92400e", border: "1px solid #f59e0b", borderRadius: 8, marginBottom: 16 }}>
          <strong>Stale data warning:</strong> No new market observation for{" "}
          <strong>{forecast.days_since_last_obs} days</strong> (last observed:{" "}
          {forecast.last_observed_date}). Treat the forecast with caution.
        </div>
      )}

      {forecast && (
        <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(180px, 1fr))", gap: 12, marginBottom: 24 }}>
          <Card label="Last Observed Price" value={`₹${forecast.last_observed_price_rs}`} sub={forecast.last_observed_date} />
          <Card label="7-Day Mean Forecast" value={`₹${forecast.predicted_price_rs}`} sub={forecast.model_used} />
          <Card
            label="Implied Change"
            value={`${forecast.predicted_change_rs >= 0 ? "+" : ""}₹${forecast.predicted_change_rs}`}
            sub="vs. last observed"
          />
          <Card
            label="Days Since Last Obs"
            value={`${forecast.days_since_last_obs}d`}
            sub={forecast.stale_data_warning ? "Stale (>3d)" : "Fresh (≤3d)"}
          />
        </div>
      )}

      <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", marginBottom: 12 }}>
        <h2 style={{ margin: 0, fontSize: 18 }}>Price History & 7-Day Rolling Mean</h2>
        <div style={{ display: "flex", gap: 8 }}>
          {[30, 90, 120, 365].map((d) => (
            <button
              key={d}
              onClick={() => setLimit(d)}
              style={{
                padding: "6px 12px",
                borderRadius: 6,
                border: "1px solid #d1d5db",
                background: limit === d ? "#111827" : "#ffffff",
                color: limit === d ? "#ffffff" : "#111827",
                cursor: "pointer",
              }}
            >
              {d}d
            </button>
          ))}
        </div>
      </div>

      <div style={{ height: 380, border: "1px solid #e5e7eb", borderRadius: 10, padding: 16, background: "#ffffff" }}>
        {loading ? (
          <p style={{ color: "#6b7280" }}>Loading price series…</p>
        ) : (
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={history} margin={{ top: 10, right: 20, left: 0, bottom: 5 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#e5e7eb" />
              <XAxis dataKey="date" tick={{ fontSize: 12 }} minTickGap={25} />
              <YAxis tick={{ fontSize: 12 }} domain={["auto", "auto"]} unit="₹" />
              <Tooltip />
              <Legend />
              <Line
                type="monotone"
                dataKey="modal_price"
                name="Observed Modal Price (₹/q)"
                stroke="#2563eb"
                strokeWidth={2}
                dot={{ r: 2 }}
                connectNulls={false}
              />
              <Line
                type="monotone"
                dataKey="roll_mean_7_obs"
                name="7-Day Obs Mean (₹/q)"
                stroke="#ea580c"
                strokeWidth={2}
                strokeDasharray="5 5"
                dot={false}
              />
            </LineChart>
          </ResponsiveContainer>
        )}
      </div>
    </div>
  );
}

function Card({ label, value, sub }) {
  return (
    <div style={{ padding: 14, border: "1px solid #e5e7eb", borderRadius: 10, background: "#f9fafb" }}>
      <div style={{ fontSize: 12, color: "#6b7280" }}>{label}</div>
      <div style={{ fontSize: 22, fontWeight: 700, margin: "4px 0" }}>{value}</div>
      <div style={{ fontSize: 12, color: "#9ca3af" }}>{sub}</div>
    </div>
  );
}