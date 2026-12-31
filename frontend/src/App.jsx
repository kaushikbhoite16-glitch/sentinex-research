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
  Moon,
  ShieldCheck,
  Sun,
  UserCheck,
  X,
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
  { id: "phase5", label: "Research Validation", icon: FlaskConical },
  { id: "alerts", label: "Alerts & Verification", icon: BellRing },
];

export default function App() {
  const [activePage, setActivePage] = useState("dashboard");
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [theme, setTheme] = useState(() => {
    try {
      return localStorage.getItem("sentinex_theme") || "dark";
    } catch {
      return "dark";
    }
  });
  const [health, setHealth] = useState(null);
  const [authUser, setAuthUser] = useState(() => getStoredAuth()?.user || null);
  const [showLogin, setShowLogin] = useState(false);
  const [loginForm, setLoginForm] = useState({ username: "", password: "" });
  const [loginError, setLoginError] = useState("");
  const [loginBusy, setLoginBusy] = useState(false);

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
    try {
      localStorage.setItem("sentinex_theme", theme);
    } catch {
      // Ignore storage errors in restricted environments
    }
  }, [theme]);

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

  useEffect(() => {
    const onKeyDown = (e) => {
      if (e.key === "Escape") {
        setShowLogin(false);
        setSidebarOpen(false);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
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
        return <DashboardPage onNavigate={setActivePage} health={health} />;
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
        return <DashboardPage onNavigate={setActivePage} health={health} />;
    }
  };

  return (
    <div className="app-shell">
      <a href="#main-content" className="skip-link">
        Skip to main content
      </a>

      <div
        className={`mobile-overlay ${sidebarOpen ? "open" : ""}`}
        onClick={() => setSidebarOpen(false)}
        aria-hidden="true"
      />

      <aside className={`sidebar ${sidebarOpen ? "open" : ""}`} aria-label="Primary Navigation">
        <div className="brand-box" style={{ justifyContent: "space-between" }}>
          <div style={{ display: "flex", alignItems: "center", gap: 12 }}>
            <div className="brand-icon" aria-hidden="true">
              <ShieldCheck size={20} />
            </div>
            <div>
              <div className="brand-title">Sentinex Research</div>
              <div className="brand-subtitle">Context-Aware Fraud Control</div>
            </div>
          </div>
          {sidebarOpen && (
            <button
              type="button"
              className="mobile-menu-btn"
              onClick={() => setSidebarOpen(false)}
              aria-label="Close navigation menu"
            >
              <X size={16} />
            </button>
          )}
        </div>

        <nav className="nav-list" aria-label="Sections">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const isActive = activePage === item.id;
            return (
              <button
                key={item.id}
                type="button"
                className={`nav-btn ${isActive ? "active" : ""}`}
                aria-current={isActive ? "page" : undefined}
                onClick={() => {
                  setActivePage(item.id);
                  setSidebarOpen(false);
                }}
              >
                <Icon size={17} aria-hidden="true" />
                {item.label}
              </button>
            );
          })}
        </nav>

        <div className="sidebar-footer" style={{ display: "grid", gap: 8 }}>
          <div>
            <div style={{ fontWeight: 600, color: "var(--text-primary)", marginBottom: 4 }}>
              Backend: {health?.status === "ok" ? "Connected" : "Checking..."}
            </div>
            <div>DB: {health?.database?.dialect || "postgresql"}</div>
            <div>Model: {health?.active_model_version || "-"}</div>
            <div>Classifier: {health?.primary_classifier || "-"}</div>
          </div>

          <div style={{ borderTop: "1px solid var(--border-subtle)", paddingTop: 8 }}>
            {authUser ? (
              <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 6 }}>
                <div style={{ color: "var(--low-green-text)", fontWeight: 600 }}>
                  {authUser.username} ({authUser.role})
                </div>
                <button
                  type="button"
                  className="btn"
                  style={{ padding: "4px 8px", fontSize: "0.72rem" }}
                  onClick={handleLogout}
                >
                  <LogOut size={12} aria-hidden="true" /> Sign out
                </button>
              </div>
            ) : (
              <button
                type="button"
                className="btn btn-primary"
                style={{ width: "100%", padding: "6px 10px", fontSize: "0.78rem" }}
                onClick={() => setShowLogin(true)}
              >
                <Lock size={13} aria-hidden="true" /> Analyst / Admin Sign In
              </button>
            )}
          </div>
        </div>
      </aside>

      <div className="main-area">
        <header className="topbar">
          <div className="topbar-left">
            <button
              type="button"
              className="mobile-menu-btn"
              onClick={() => setSidebarOpen((prev) => !prev)}
              aria-label="Open navigation menu"
              aria-expanded={sidebarOpen}
            >
              <Menu size={18} aria-hidden="true" />
            </button>
            <div>
              <h1 className="page-title">{currentNav.label}</h1>
              <p className="page-subtitle">
                Behavioural Stability &amp; Uncertainty-Based Decision Control for Digital Payments
              </p>
            </div>
          </div>
          <div className="topbar-actions">
            <button
              type="button"
              className="btn"
              onClick={() => setTheme((prev) => (prev === "dark" ? "light" : "dark"))}
              aria-label={`Switch to ${theme === "dark" ? "light" : "dark"} mode`}
              title={`Switch to ${theme === "dark" ? "light" : "dark"} mode`}
            >
              {theme === "dark" ? (
                <>
                  <Sun size={15} aria-hidden="true" /> Light Mode
                </>
              ) : (
                <>
                  <Moon size={15} aria-hidden="true" /> Dark Mode
                </>
              )}
            </button>
            <div className="sim-pill">Simulated Research Environment Only</div>
          </div>
        </header>

        <main id="main-content" className="content-wrap" tabIndex={-1}>
          {renderPage()}
        </main>
      </div>

      {showLogin && (
        <div
          role="dialog"
          aria-modal="true"
          aria-labelledby="login-dialog-title"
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
              <h2 id="login-dialog-title" className="card-title">
                Operator Authentication
              </h2>
              <button type="button" className="btn" onClick={() => setShowLogin(false)}>
                Close
              </button>
            </div>
            <p style={{ fontSize: "0.8rem", color: "var(--text-secondary)", marginTop: 0 }}>
              Analyst role authorizes alert verification and audit log inspection. Admin role
              authorizes model retraining and version rollback.
            </p>
            {loginError && <div className="banner-error">{loginError}</div>}
            <form onSubmit={handleLoginSubmit} style={{ display: "grid", gap: 12 }}>
              <div className="form-field">
                <label htmlFor="auth-username">Username</label>
                <input
                  id="auth-username"
                  autoFocus
                  value={loginForm.username}
                  onChange={(e) => setLoginForm({ ...loginForm, username: e.target.value })}
                  required
                />
              </div>
              <div className="form-field">
                <label htmlFor="auth-password">Password</label>
                <input
                  id="auth-password"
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
