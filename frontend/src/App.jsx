import React, { useEffect, useState } from "react";
import {
  Activity,
  BarChart3,
  BellRing,
  Cpu,
  FlaskConical,
  History,
  LayoutDashboard,
  Lock,
  LogOut,
  Menu,
  ShieldCheck,
  UserCheck,
} from "lucide-react";
import { api, getStoredAuth } from "./services/api";
import DashboardPage from "./pages/DashboardPage";
import SimulatorPage from "./pages/SimulatorPage";
import HistoryPage from "./pages/HistoryPage";
import FraudAnalysisPage from "./pages/FraudAnalysisPage";
import CustomerProfilePage from "./pages/CustomerProfilePage";
import ModelPerformancePage from "./pages/ModelPerformancePage";
import Phase5ValidationPage from "./pages/Phase5ValidationPage";
import AlertsPage from "./pages/AlertsPage";

const NAV_ITEMS = [
  { id: "dashboard", label: "Main Dashboard", icon: LayoutDashboard },
  { id: "simulator", label: "Live Monitoring", icon: Activity },
  { id: "history", label: "Transaction History", icon: History },
  { id: "analysis", label: "Fraud Analysis", icon: BarChart3 },
  { id: "customer", label: "Customer Behaviour", icon: UserCheck },
  { id: "model", label: "Model Performance", icon: Cpu },
  { id: "phase5", label: "Phase 5 Validation", icon: FlaskConical },
  { id: "alerts", label: "Alerts & Verification", icon: BellRing },
];

export default function App() {
  const [activePage, setActivePage] = useState("dashboard");
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [health, setHealth] = useState(null);
  const [authUser, setAuthUser] = useState(() => getStoredAuth()?.user || null);
  const [showLogin, setShowLogin] = useState(false);
  const [loginForm, setLoginForm] = useState({ username: "", password: "" });
  const [loginError, setLoginError] = useState("");
  const [loginBusy, setLoginBusy] = useState(false);

  useEffect(() => {
    api.getHealth().then(setHealth).catch(() => {});
    if (getStoredAuth()?.token) {
      api
        .getAuthMe()
        .then((res) => setAuthUser({ username: res.username, role: res.role }))
        .catch(() => {
          api.logout();
          setAuthUser(null);
        });
    }
  }, []);

  const handleLoginSubmit = async (e) => {
    e.preventDefault();
    setLoginError("");
    setLoginBusy(true);
    try {
      const res = await api.login(loginForm.username.trim(), loginForm.password);
      setAuthUser({ username: res.username, role: res.role });
      setShowLogin(false);
      setLoginForm({ username: "", password: "" });
    } catch (err) {
      setLoginError(err.message || "Authentication failed.");
    } finally {
      setLoginBusy(false);
    }
  };

  const handleLogout = () => {
    api.logout();
    setAuthUser(null);
  };

  const currentNav = NAV_ITEMS.find((n) => n.id === activePage) || NAV_ITEMS[0];

  const renderPage = () => {
    switch (activePage) {
      case "dashboard":
        return <DashboardPage onNavigate={setActivePage} />;
      case "simulator":
        return <SimulatorPage />;
      case "history":
        return <HistoryPage />;
      case "analysis":
        return <FraudAnalysisPage />;
      case "customer":
        return <CustomerProfilePage />;
      case "model":
        return <ModelPerformancePage authUser={authUser} onRequestLogin={() => setShowLogin(true)} />;
      case "phase5":
        return <Phase5ValidationPage />;
      case "alerts":
        return <AlertsPage authUser={authUser} onRequestLogin={() => setShowLogin(true)} />;
      default:
        return <DashboardPage onNavigate={setActivePage} />;
    }
  };

  return (
    <div className="app-shell">
      <aside className={`sidebar ${sidebarOpen ? "open" : ""}`}>
        <div className="brand-box">
          <div className="brand-icon">
            <ShieldCheck size={20} />
          </div>
          <div>
            <div className="brand-title">Sentinex Research</div>
            <div className="brand-subtitle">Context-Aware Fraud Control</div>
          </div>
        </div>

        <nav className="nav-list">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            return (
              <button
                key={item.id}
                className={`nav-btn ${activePage === item.id ? "active" : ""}`}
                onClick={() => {
                  setActivePage(item.id);
                  setSidebarOpen(false);
                }}
              >
                <Icon size={17} />
                {item.label}
              </button>
            );
          })}
        </nav>

        <div className="sidebar-footer" style={{ display: "grid", gap: 8 }}>
          <div>
            <div style={{ fontWeight: 600, color: "#cbd5e1", marginBottom: 4 }}>
              Backend: {health?.status === "ok" ? "Connected" : "Checking..."}
            </div>
            <div>DB: {health?.database?.dialect || "-"}</div>
            <div>Model: {health?.active_model_version || "-"}</div>
            <div>Classifier: {health?.primary_classifier || "-"}</div>
          </div>

          <div style={{ borderTop: "1px solid rgba(148, 163, 184, 0.16)", paddingTop: 8 }}>
            {authUser ? (
              <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 6 }}>
                <div>
                  <div style={{ color: "#34d399", fontWeight: 600 }}>
                    {authUser.username} ({authUser.role})
                  </div>
                </div>
                <button className="btn" style={{ padding: "4px 8px", fontSize: "0.72rem" }} onClick={handleLogout}>
                  <LogOut size={12} /> Sign out
                </button>
              </div>
            ) : (
              <button
                className="btn btn-primary"
                style={{ width: "100%", padding: "6px 10px", fontSize: "0.78rem" }}
                onClick={() => setShowLogin(true)}
              >
                <Lock size={13} /> Analyst / Admin Sign In
              </button>
            )}
          </div>
        </div>
      </aside>

      <div className="main-area">
        <header className="topbar">
          <div className="topbar-left">
            <button
              className="mobile-menu-btn"
              onClick={() => setSidebarOpen((prev) => !prev)}
              aria-label="Toggle navigation"
            >
              <Menu size={18} />
            </button>
            <div>
              <h1 className="page-title">{currentNav.label}</h1>
              <p className="page-subtitle">
                Behavioural Stability &amp; Uncertainty-Based Decision Control for Digital Payments
              </p>
            </div>
          </div>
          <div className="sim-pill">Simulated Research Environment Only</div>
        </header>

        <main className="content-wrap">{renderPage()}</main>
      </div>

      {showLogin && (
        <div
          style={{
            position: "fixed",
            inset: 0,
            background: "rgba(2, 6, 23, 0.78)",
            display: "flex",
            alignItems: "center",
            justifyContent: "center",
            zIndex: 60,
            padding: 16,
          }}
        >
          <div className="card" style={{ width: "100%", maxWidth: 400 }}>
            <div className="card-header">
              <h3 className="card-title">Operator Authentication</h3>
              <button className="btn" onClick={() => setShowLogin(false)}>
                Close
              </button>
            </div>
            <p style={{ fontSize: "0.8rem", color: "#94a3b8", marginTop: 0 }}>
              Analyst role authorizes alert verification and audit log inspection. Admin role
              authorizes model retraining and version rollback.
            </p>
            {loginError && <div className="banner-error">{loginError}</div>}
            <form onSubmit={handleLoginSubmit} style={{ display: "grid", gap: 12 }}>
              <div className="form-field">
                <label>Username</label>
                <input
                  value={loginForm.username}
                  onChange={(e) => setLoginForm({ ...loginForm, username: e.target.value })}
                  required
                />
              </div>
              <div className="form-field">
                <label>Password</label>
                <input
                  type="password"
                  value={loginForm.password}
                  onChange={(e) => setLoginForm({ ...loginForm, password: e.target.value })}
                  required
                />
              </div>
              <button type="submit" className="btn btn-primary" disabled={loginBusy}>
                {loginBusy ? "Signing in..." : "Sign In"}
              </button>
            </form>
          </div>
        </div>
      )}
    </div>
  );
}
