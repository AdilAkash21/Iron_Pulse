import LiveMonitoring from './LiveMonitoring'

export default function LiveMonitoringPage() {
  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand-block">
          <div className="brand-dot" />
          <div>
            <p className="eyebrow">Predictive maintenance</p>
            <h2>IronPulse</h2>
          </div>
        </div>

        <nav className="nav" aria-label="Main navigation">
          <a className="nav-item" href="/">Operations Dashboard</a>
          <a className="nav-item active" href="/live-monitoring" aria-current="page">
            Live Monitoring
          </a>
        </nav>

        <div className="system-card">
          <div className="system-card-heading">
            <span className="system-card-indicator" aria-hidden="true" />
            <div>
              <p className="eyebrow">Live operations</p>
              <strong>Sensor monitoring</strong>
            </div>
          </div>
          <p className="system-card-copy">
            Streaming readings and advisory predictions for registered machines.
          </p>
        </div>
      </aside>

      <main className="main-panel">
        <header className="topbar live-monitoring-page-topbar">
          <div className="topbar-heading">
            <p className="eyebrow">IronPulse Operations</p>
            <h1>Live Monitoring</h1>
          </div>
          <a className="secondary-button" href="/">Back to dashboard</a>
        </header>
        <LiveMonitoring />
      </main>
    </div>
  )
}
