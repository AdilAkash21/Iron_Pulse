import { useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from 'react'
import { fetchJson, newTrainingJobId } from './api'
import './RecordsPage.css'

type TrainingRecord = {
  id: number
  record_id: string
  training_job_id: string
  experiment_name: string
  model_name: string
  model_type: string
  experiment_category: string
  dataset_id: number | null
  dataset_name: string | null
  dataset_fingerprint: string | null
  dataset_row_count: number | null
  dataset_feature_count: number | null
  target_column: string | null
  selected_features: string[]
  status: 'completed' | 'failed' | 'in_progress'
  is_saved: boolean
  parent_record_id: number | null
  model_version: string | null
  created_at: string | null
  started_at: string | null
  completed_at: string | null
  duration_seconds: number | null
  evaluation_metrics: Record<string, unknown>
  error_details: string | null
}

type RecordDetail = TrainingRecord & {
  dataset_available: boolean
  feature_mapping: Record<string, unknown>
  preprocessing_config: unknown
  model_parameters: unknown
  training_config: Record<string, unknown>
  prediction_results: Record<string, unknown>
  experiment_ids: number[]
  logs: Array<{ at?: string; level?: string; message?: string }>
}

type DatasetOption = {
  id: number
  name: string
  source: string
  fingerprint: string | null
}

type RecordsResponse = {
  items: TrainingRecord[]
  total: number
  page: number
  page_size: number
  counts: {
    total: number
    completed: number
    failed: number
    in_progress: number
    saved: number
  }
}

type Comparison = {
  compatible: boolean
  message: string
  records: Array<{
    id: number
    record_id: string
    experiment_name: string
    model_name: string
    model_type: string
    dataset_name: string | null
    target_column: string | null
    selected_features: string[]
    training_config: Record<string, unknown>
  }>
  metrics: Array<{
    name: string
    values: Array<{ record_id: number; value: number }>
  }>
}

const PAGE_SIZE = 20

function pretty(value: unknown): string {
  return JSON.stringify(value ?? {}, null, 2)
}

function formatDate(value: string | null): string {
  if (!value) return 'Unavailable'
  const parsed = new Date(value)
  return Number.isNaN(parsed.getTime()) ? 'Unavailable' : parsed.toLocaleString()
}

function formatDuration(value: number | null): string {
  if (value === null || !Number.isFinite(value)) return 'Unavailable'
  if (value < 60) return `${value.toFixed(1)} sec`
  const minutes = Math.floor(value / 60)
  const seconds = Math.round(value % 60)
  return `${minutes} min ${seconds} sec`
}

function formatLabel(value: string): string {
  return value
    .replace(/_/g, ' ')
    .replace(/\b\w/g, (letter) => letter.toUpperCase())
}

function metricPreview(metrics: Record<string, unknown>): string {
  const entries = Object.entries(metrics).filter(([, value]) => (
    typeof value === 'number' && Number.isFinite(value)
  ))
  if (entries.length) {
    return entries.slice(0, 2).map(([name, value]) => `${formatLabel(name)} ${Number(value).toFixed(3)}`).join(' · ')
  }
  for (const split of ['test', 'validation']) {
    const splitMetrics = metrics[split]
    if (typeof splitMetrics !== 'object' || splitMetrics === null || Array.isArray(splitMetrics)) continue
    const splitEntries = Object.entries(splitMetrics).filter(([, value]) => (
      typeof value === 'number' && Number.isFinite(value)
    ))
    if (splitEntries.length) {
      return splitEntries.slice(0, 2)
        .map(([name, value]) => `${formatLabel(split)} ${formatLabel(name)} ${Number(value).toFixed(3)}`)
        .join(' · ')
    }
  }
  const horizons = metrics.horizons
  if (Array.isArray(horizons)) {
    const available = horizons.find((item) => (
      typeof item === 'object'
      && item !== null
      && 'status' in item
      && (item as { status?: string }).status === 'completed'
    )) as { horizon?: number; unit?: string } | undefined
    if (available) return `Horizon ${available.horizon ?? '—'} ${available.unit ?? ''}`.trim()
  }
  return 'No evaluation metrics recorded'
}

function statusLabel(status: TrainingRecord['status']): string {
  if (status === 'in_progress') return 'In Progress'
  return status === 'completed' ? 'Completed' : 'Failed'
}

function makeSearchParams(values: Record<string, string>): string {
  const params = new URLSearchParams()
  Object.entries(values).forEach(([key, value]) => {
    if (value) params.set(key, value)
  })
  return params.toString()
}

function RecordsNavigation() {
  return (
    <aside className="sidebar records-sidebar">
      <a className="brand-block records-brand" href="/" aria-label="IronPulse overview">
        <div className="brand-dot" />
        <div>
          <p className="eyebrow">Predictive maintenance</p>
          <h2>IronPulse</h2>
        </div>
      </a>
      <nav className="nav" aria-label="Main navigation">
        <a className="nav-item" href="/">Overview</a>
        <a className="nav-item" href="/live-monitoring">Live Monitoring</a>
        <a className="nav-item active" href="/records" aria-current="page">
          <svg aria-hidden="true" viewBox="0 0 20 20" fill="none">
            <path d="M4 3.5h8l4 4v9H4v-13Z" stroke="currentColor" strokeWidth="1.5" strokeLinejoin="round" />
            <path d="M12 3.5v4h4M7 11h6M7 14h6" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" />
          </svg>
          Records
        </a>
      </nav>
      <div className="system-card records-system-card">
        <div className="system-card-heading">
          <span className="system-card-indicator" aria-hidden="true" />
          <div>
            <p className="eyebrow">Training history</p>
            <strong>Persistent records</strong>
          </div>
        </div>
        <p className="system-card-copy">
          Historical results are shown as saved and are not recalculated.
        </p>
      </div>
    </aside>
  )
}

function RecordsPage() {
  const path = window.location.pathname.replace(/\/+$/, '')
  const detailMatch = path.match(/^\/records\/(\d+)$/)
  const detailId = detailMatch ? Number(detailMatch[1]) : null
  const [records, setRecords] = useState<RecordsResponse | null>(null)
  const [detail, setDetail] = useState<RecordDetail | null>(null)
  const [replacementDatasets, setReplacementDatasets] = useState<DatasetOption[]>([])
  const [replacementDatasetId, setReplacementDatasetId] = useState('')
  const [comparison, setComparison] = useState<Comparison | null>(null)
  const [search, setSearch] = useState('')
  const [status, setStatus] = useState('')
  const [modelType, setModelType] = useState('')
  const [category, setCategory] = useState('')
  const [savedFilter, setSavedFilter] = useState('')
  const [dateFrom, setDateFrom] = useState('')
  const [dateTo, setDateTo] = useState('')
  const [sort, setSort] = useState('newest')
  const [page, setPage] = useState(1)
  const [selectedIds, setSelectedIds] = useState<Set<number>>(() => new Set())
  const [savedStatusById, setSavedStatusById] = useState<Record<number, boolean>>({})
  const [loading, setLoading] = useState(true)
  const [detailLoading, setDetailLoading] = useState(false)
  const [pendingAction, setPendingAction] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [detailError, setDetailError] = useState<string | null>(null)
  const [actionMessage, setActionMessage] = useState<string | null>(null)
  const hasLoadedRecords = useRef(false)

  const query = useMemo(() => makeSearchParams({
    search,
    status,
    model_type: modelType,
    category,
    saved: savedFilter,
    date_from: dateFrom,
    date_to: dateTo,
    sort,
    page: String(page),
    page_size: String(PAGE_SIZE),
  }), [category, dateFrom, dateTo, modelType, page, savedFilter, search, sort, status])

  const loadRecords = useCallback(async () => {
    if (!detailId && !hasLoadedRecords.current) setLoading(true)
    setError(null)
    try {
      const response = await fetchJson<RecordsResponse>(`/api/records?${query}`)
      setRecords(response)
      hasLoadedRecords.current = true
      setSavedStatusById((current) => ({
        ...current,
        ...Object.fromEntries(response.items.map((item) => [item.id, item.is_saved])),
      }))
    } catch (loadError) {
      setError(loadError instanceof Error ? loadError.message : 'Could not load training records.')
    } finally {
      setLoading(false)
    }
  }, [detailId, query])

  useEffect(() => {
    const timer = window.setTimeout(() => {
      void loadRecords()
    }, search ? 220 : 0)
    return () => window.clearTimeout(timer)
  }, [loadRecords, search])

  useEffect(() => {
    if (!records?.items.some((item) => item.status === 'in_progress')) return
    const timer = window.setInterval(() => {
      void loadRecords()
    }, 2500)
    return () => window.clearInterval(timer)
  }, [loadRecords, records?.items])

  useEffect(() => {
    if (detailId === null) return
    let active = true
    fetchJson<RecordDetail>(`/api/records/${detailId}`)
      .then((record) => {
        if (active) setDetail(record)
      })
      .catch((loadError: unknown) => {
        if (active) {
          setDetailError(loadError instanceof Error ? loadError.message : 'Could not load this training record.')
        }
      })
      .finally(() => {
        if (active) setDetailLoading(false)
      })
    return () => {
      active = false
    }
  }, [detailId])

  useEffect(() => {
    if (!detail || detail.dataset_available || !detail.dataset_fingerprint) return
    let active = true
    fetchJson<DatasetOption[]>('/api/datasets?workflow_scope=operations')
      .then((datasets) => {
        if (active) {
          setReplacementDatasets(datasets.filter((dataset) => (
            dataset.id !== detail.dataset_id
            && dataset.fingerprint === detail.dataset_fingerprint
          )))
        }
      })
      .catch((loadError: unknown) => {
        if (active) {
          setDetailError(loadError instanceof Error ? loadError.message : 'Could not load available datasets.')
        }
      })
    return () => {
      active = false
    }
  }, [detail])

  const selectedSavedCount = Array.from(selectedIds).filter((id) => savedStatusById[id] === true).length
  const pageCount = Math.max(1, Math.ceil((records?.total ?? 0) / PAGE_SIZE))
  const allCurrentPageSelected = Boolean(
    records?.items.length
      && records.items.every((item) => selectedIds.has(item.id)),
  )

  const updateSaved = async (recordId: number, isSaved: boolean) => {
    setPendingAction(true)
    setActionMessage(null)
    try {
      await fetchJson(`/api/records/${recordId}/save`, {
        method: 'PATCH',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ is_saved: isSaved }),
      })
      setSavedStatusById((current) => ({ ...current, [recordId]: isSaved }))
      if (detail?.id === recordId) setDetail({ ...detail, is_saved: isSaved })
      setActionMessage(isSaved ? 'Record saved.' : 'Record unsaved.')
      await loadRecords()
    } catch (saveError) {
      setError(saveError instanceof Error ? saveError.message : 'Could not update the saved state.')
    } finally {
      setPendingAction(false)
    }
  }

  const bulkSave = async (isSaved: boolean) => {
    const ids = Array.from(selectedIds)
    if (!ids.length) return
    setPendingAction(true)
    setActionMessage(null)
    try {
      await fetchJson('/api/records/bulk-save', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ record_ids: ids, is_saved: isSaved }),
      })
      setSavedStatusById((current) => ({
        ...current,
        ...Object.fromEntries(ids.map((id) => [id, isSaved])),
      }))
      setActionMessage(`${ids.length} record${ids.length === 1 ? '' : 's'} ${isSaved ? 'saved' : 'unsaved'}.`)
      await loadRecords()
    } catch (saveError) {
      setError(saveError instanceof Error ? saveError.message : 'Could not update the selected records.')
    } finally {
      setPendingAction(false)
    }
  }

  const deleteOne = async (record: TrainingRecord) => {
    const savedNotice = record.is_saved
      ? '\n\nThis record is saved. Confirm that you intend to permanently delete this saved record.'
      : ''
    if (!window.confirm(
      `Are you sure you want to permanently delete this training record? This action cannot be undone.${savedNotice}`,
    )) return
    setPendingAction(true)
    setActionMessage(null)
    try {
      await fetchJson(`/api/records/${record.id}`, { method: 'DELETE' })
      setSelectedIds((current) => {
        const next = new Set(current)
        next.delete(record.id)
        return next
      })
      setActionMessage(`${record.record_id} was permanently deleted.`)
      if (detailId === record.id) {
        window.location.assign('/records')
        return
      }
      await loadRecords()
    } catch (deleteError) {
      setError(deleteError instanceof Error ? deleteError.message : 'Could not delete the training record.')
    } finally {
      setPendingAction(false)
    }
  }

  const bulkDelete = async () => {
    const ids = Array.from(selectedIds)
    if (!ids.length) return
    const savedNotice = selectedSavedCount
      ? ` ${selectedSavedCount} of them are saved; confirm that you intend to permanently delete those saved records too.`
      : ''
    if (!window.confirm(
      `Permanently delete ${ids.length} selected training record${ids.length === 1 ? '' : 's'}? This action cannot be undone.${savedNotice}`,
    )) return
    setPendingAction(true)
    setActionMessage(null)
    try {
      await fetchJson('/api/records/bulk-delete', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ record_ids: ids }),
      })
      setSelectedIds(new Set())
      setActionMessage(`${ids.length} training record${ids.length === 1 ? '' : 's'} permanently deleted.`)
      await loadRecords()
    } catch (deleteError) {
      setError(deleteError instanceof Error ? deleteError.message : 'Could not delete the selected records.')
    } finally {
      setPendingAction(false)
    }
  }

  const compareSelected = async () => {
    const ids = Array.from(selectedIds)
    if (ids.length < 2 || ids.length > 10) return
    setPendingAction(true)
    setError(null)
    setComparison(null)
    try {
      setComparison(await fetchJson<Comparison>('/api/records/compare', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ record_ids: ids }),
      }))
    } catch (compareError) {
      setError(compareError instanceof Error ? compareError.message : 'Could not compare the selected records.')
    } finally {
      setPendingAction(false)
    }
  }

  const rerun = async (record: RecordDetail, selectedDatasetId?: number) => {
    setPendingAction(true)
    setError(null)
    try {
      const result = await fetchJson<{ record: { id: number } }>(
        `/api/records/${record.id}/rerun`,
        {
          method: 'POST',
          headers: {
            'Idempotency-Key': newTrainingJobId(),
            ...(selectedDatasetId ? { 'Content-Type': 'application/json' } : {}),
          },
          ...(selectedDatasetId ? { body: JSON.stringify({ dataset_id: selectedDatasetId }) } : {}),
        },
      )
      window.location.assign(`/records/${result.record.id}`)
    } catch (rerunError) {
      setDetailError(rerunError instanceof Error ? rerunError.message : 'Could not rerun this experiment.')
    } finally {
      setPendingAction(false)
    }
  }

  const toggleSelection = (recordId: number) => {
    setSelectedIds((current) => {
      const next = new Set(current)
      if (next.has(recordId)) next.delete(recordId)
      else next.add(recordId)
      return next
    })
  }

  const toggleCurrentPage = () => {
    if (!records) return
    setSelectedIds((current) => {
      const next = new Set(current)
      if (allCurrentPageSelected) records.items.forEach((item) => next.delete(item.id))
      else records.items.forEach((item) => next.add(item.id))
      return next
    })
  }

  const clearFilters = () => {
    setSearch('')
    setStatus('')
    setModelType('')
    setCategory('')
    setSavedFilter('')
    setDateFrom('')
    setDateTo('')
    setSort('newest')
    setPage(1)
  }

  return (
    <div className="app-shell records-app-shell">
      <RecordsNavigation />
      <main className="records-main">
        <header className="records-header">
          <div>
            <p className="eyebrow">Model lifecycle</p>
            <h1>{detailId ? 'Training record' : 'Records'}</h1>
            <p className="records-subtitle">
              Persistent history for all training and evaluation runs. Live Monitoring events are excluded.
            </p>
          </div>
          {detailId && <a className="records-back-link" href="/records">← All records</a>}
        </header>

        {error && <div className="records-alert records-alert-error" role="alert">{error}</div>}
        {actionMessage && <div className="records-alert records-alert-success" role="status">{actionMessage}</div>}

        {detailId !== null ? (
          <RecordDetails
            record={detail}
            loading={detailLoading}
            error={detailError}
            pending={pendingAction}
            replacementDatasets={replacementDatasets}
            replacementDatasetId={replacementDatasetId}
            onReplacementDatasetChange={setReplacementDatasetId}
            onSave={(record) => void updateSaved(record.id, !record.is_saved)}
            onDelete={(record) => void deleteOne(record)}
            onRerun={(record, selectedDataset) => void rerun(record, selectedDataset)}
          />
        ) : (
          <>
            <section className="records-summary-grid" aria-label="Training record totals">
              <SummaryCard label="Total records" value={records?.counts.total ?? '—'} />
              <SummaryCard label="Completed" value={records?.counts.completed ?? '—'} tone="completed" />
              <SummaryCard label="Failed" value={records?.counts.failed ?? '—'} tone="failed" />
              <SummaryCard label="In progress" value={records?.counts.in_progress ?? '—'} tone="progress" />
              <SummaryCard label="Saved" value={records?.counts.saved ?? '—'} tone="saved" />
            </section>

            <section className="records-panel" aria-label="Training record history">
              <div className="records-filter-grid">
                <label className="records-search">
                  <span>Search records</span>
                  <input
                    type="search"
                    value={search}
                    onChange={(event) => {
                      setSearch(event.target.value)
                      setPage(1)
                    }}
                    placeholder="Experiment, dataset, model, or record ID"
                  />
                </label>
                <label>
                  <span>Status</span>
                  <select value={status} onChange={(event) => {
                    setStatus(event.target.value)
                    setPage(1)
                  }}>
                    <option value="">All statuses</option>
                    <option value="completed">Completed</option>
                    <option value="failed">Failed</option>
                    <option value="in_progress">In Progress</option>
                  </select>
                </label>
                <label>
                  <span>Model type</span>
                  <select value={modelType} onChange={(event) => {
                    setModelType(event.target.value)
                    setPage(1)
                  }}>
                    <option value="">All model types</option>
                    <option value="classification">Failure classification</option>
                    <option value="rul_regression">RUL regression</option>
                    <option value="future_failure_forecast">Future-failure forecast</option>
                    <option value="model_evaluation">Model evaluation</option>
                  </select>
                </label>
                <label>
                  <span>Experiment category</span>
                  <select value={category} onChange={(event) => {
                    setCategory(event.target.value)
                    setPage(1)
                  }}>
                    <option value="">All categories</option>
                    <option value="classification">Failure prediction</option>
                    <option value="rul_regression">RUL</option>
                    <option value="future_failure_forecast">Future failure</option>
                    <option value="model_evaluation">Evaluation</option>
                  </select>
                </label>
                <label>
                  <span>Saved</span>
                  <select value={savedFilter} onChange={(event) => {
                    setSavedFilter(event.target.value)
                    setPage(1)
                  }}>
                    <option value="">All records</option>
                    <option value="true">Saved</option>
                    <option value="false">Not saved</option>
                  </select>
                </label>
                <label>
                  <span>From</span>
                  <input type="date" value={dateFrom} onChange={(event) => {
                    setDateFrom(event.target.value)
                    setPage(1)
                  }} />
                </label>
                <label>
                  <span>To</span>
                  <input type="date" value={dateTo} onChange={(event) => {
                    setDateTo(event.target.value)
                    setPage(1)
                  }} />
                </label>
                <label>
                  <span>Sort by</span>
                  <select value={sort} onChange={(event) => {
                    setSort(event.target.value)
                    setPage(1)
                  }}>
                    <option value="newest">Newest first</option>
                    <option value="oldest">Oldest first</option>
                    <option value="experiment_name">Experiment name</option>
                    <option value="duration">Training duration</option>
                    <option value="status">Training status</option>
                  </select>
                </label>
                <button type="button" className="records-clear-button" onClick={clearFilters}>
                  Clear filters
                </button>
              </div>

              {selectedIds.size > 0 && (
                <div className="records-bulk-bar" role="region" aria-label="Selected record actions">
                  <div>
                    <strong>{selectedIds.size} selected</strong>
                    <button type="button" className="records-link-button" onClick={() => setSelectedIds(new Set())}>
                      Clear selection
                    </button>
                  </div>
                  {Array.from(selectedIds).some((id) => savedStatusById[id] === false) && (
                    <button type="button" disabled={pendingAction} onClick={() => void bulkSave(true)}>Save selected</button>
                  )}
                  {selectedSavedCount > 0 && (
                    <button type="button" disabled={pendingAction} onClick={() => void bulkSave(false)}>Unsave selected</button>
                  )}
                  <button
                    type="button"
                    disabled={pendingAction || selectedIds.size < 2 || selectedIds.size > 10}
                    onClick={() => void compareSelected()}
                  >
                    Compare selected
                  </button>
                  <button type="button" className="records-danger-button" disabled={pendingAction} onClick={() => void bulkDelete()}>
                    Permanently delete
                  </button>
                  {selectedIds.size > 10 && <small>Compare supports 2–10 records at a time.</small>}
                </div>
              )}

              {comparison && <ComparisonPanel comparison={comparison} onClose={() => setComparison(null)} />}

              <div className="records-table-wrap">
                <table className="records-table">
                  <thead>
                    <tr>
                      <th>
                        <input
                          aria-label="Select all records on this page"
                          type="checkbox"
                          checked={allCurrentPageSelected}
                          onChange={toggleCurrentPage}
                        />
                      </th>
                      <th>Experiment</th>
                      <th>Model / type</th>
                      <th>Dataset</th>
                      <th>Training date</th>
                      <th>Duration</th>
                      <th>Status</th>
                      <th>Metrics</th>
                      <th aria-label="Actions" />
                    </tr>
                  </thead>
                  <tbody>
                    {records?.items.map((record) => (
                      <tr key={record.id}>
                        <td>
                          <input
                            aria-label={`Select ${record.record_id}`}
                            type="checkbox"
                            checked={selectedIds.has(record.id)}
                            onChange={() => toggleSelection(record.id)}
                          />
                        </td>
                        <td>
                          <a className="records-experiment-link" href={`/records/${record.id}`}>
                            <strong>{record.experiment_name}</strong>
                            <small>{record.record_id}{record.is_saved ? ' · Saved' : ''}</small>
                          </a>
                        </td>
                        <td>
                          <strong>{formatLabel(record.model_name)}</strong>
                          <small>{formatLabel(record.model_type)}</small>
                        </td>
                        <td>
                          <span>{record.dataset_name ?? 'Unavailable'}</span>
                          <small>{record.dataset_row_count?.toLocaleString() ?? '—'} rows</small>
                        </td>
                        <td>{formatDate(record.created_at)}</td>
                        <td>{formatDuration(record.duration_seconds)}</td>
                        <td><StatusBadge status={record.status} /></td>
                        <td className="records-metrics-cell">{metricPreview(record.evaluation_metrics)}</td>
                        <td>
                          <button
                            type="button"
                            className={record.is_saved ? 'records-icon-button saved' : 'records-icon-button'}
                            aria-label={record.is_saved ? `Unsave ${record.record_id}` : `Save ${record.record_id}`}
                            title={record.is_saved ? 'Unsave record' : 'Save record'}
                            disabled={pendingAction}
                            onClick={() => void updateSaved(record.id, !record.is_saved)}
                          >
                            {record.is_saved ? '★' : '☆'}
                          </button>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
                {loading && <div className="records-state">Loading training records…</div>}
                {!loading && !error && records?.items.length === 0 && (
                  <div className="records-empty">
                    <span className="records-empty-icon" aria-hidden="true">▤</span>
                    <h2>No training records found</h2>
                    <p>
                      Training experiments will appear here automatically. Adjust your filters or run a supported training workflow.
                    </p>
                    <button type="button" onClick={clearFilters}>Clear filters</button>
                  </div>
                )}
              </div>

              {records && records.total > 0 && (
                <footer className="records-pagination">
                  <span>
                    Showing {(page - 1) * PAGE_SIZE + 1}–{Math.min(page * PAGE_SIZE, records.total)} of {records.total}
                  </span>
                  <div>
                    <button type="button" disabled={page <= 1} onClick={() => setPage((current) => Math.max(1, current - 1))}>
                      Previous
                    </button>
                    <span>Page {page} of {pageCount}</span>
                    <button type="button" disabled={page >= pageCount} onClick={() => setPage((current) => Math.min(pageCount, current + 1))}>
                      Next
                    </button>
                  </div>
                </footer>
              )}
            </section>
          </>
        )}
      </main>
    </div>
  )
}

function SummaryCard({
  label,
  value,
  tone,
}: {
  label: string
  value: number | string
  tone?: string
}) {
  return (
    <article className={`records-summary-card${tone ? ` ${tone}` : ''}`}>
      <span>{label}</span>
      <strong>{value}</strong>
    </article>
  )
}

function StatusBadge({ status }: { status: TrainingRecord['status'] }) {
  return <span className={`records-status records-status-${status}`}>{statusLabel(status)}</span>
}

function RecordDetails({
  record,
  loading,
  error,
  pending,
  replacementDatasets,
  replacementDatasetId,
  onReplacementDatasetChange,
  onSave,
  onDelete,
  onRerun,
}: {
  record: RecordDetail | null
  loading: boolean
  error: string | null
  pending: boolean
  replacementDatasets: DatasetOption[]
  replacementDatasetId: string
  onReplacementDatasetChange: (value: string) => void
  onSave: (record: RecordDetail) => void
  onDelete: (record: RecordDetail) => void
  onRerun: (record: RecordDetail, datasetId?: number) => void
}) {
  if (loading) return <div className="records-panel records-state">Loading record details…</div>
  if (error || !record) {
    return (
      <div className="records-panel records-state records-alert-error" role="alert">
        {error ?? 'This training record could not be found.'}
      </div>
    )
  }

  return (
    <section className="records-detail-layout">
      <div className="records-detail-heading">
        <div>
          <div className="records-title-line">
            <h2>{record.experiment_name}</h2>
            <StatusBadge status={record.status} />
          </div>
          <p>{record.record_id} · {formatLabel(record.model_type)} · {record.dataset_name ?? 'Dataset unavailable'}</p>
        </div>
        <div className="records-detail-actions">
          <button type="button" disabled={pending} onClick={() => onSave(record)}>
            {record.is_saved ? 'Unsave' : 'Save'}
          </button>
          {['classification', 'rul_regression', 'future_failure_forecast'].includes(record.model_type) && (
          <button
            type="button"
            disabled={
              pending
              || record.status === 'in_progress'
              || (!record.dataset_available
                && !replacementDatasets.some((dataset) => String(dataset.id) === replacementDatasetId))
            }
            onClick={() => onRerun(
              record,
              !record.dataset_available && replacementDatasetId
                ? Number(replacementDatasetId)
                : undefined,
            )}
          >
            Re-run
          </button>
          )}
          <button type="button" className="records-danger-button" disabled={pending} onClick={() => onDelete(record)}>
            Permanently delete
          </button>
        </div>
      </div>

      {!record.dataset_available && record.model_type !== 'future_failure_forecast' && (
        <div className="records-alert records-alert-error">
          The original dataset is unavailable. Upload the same dataset version to enable rerunning.
        </div>
      )}
      {!record.dataset_available && replacementDatasets.length > 0 && (
        <label className="records-replacement-dataset">
          <span>Matching replacement dataset</span>
          <select
            value={replacementDatasetId}
            onChange={(event) => onReplacementDatasetChange(event.target.value)}
          >
            <option value="">Select a matching dataset</option>
            {replacementDatasets.map((dataset) => (
              <option value={dataset.id} key={dataset.id}>{dataset.name} · {formatLabel(dataset.source)}</option>
            ))}
          </select>
          <small>The selected file must match the original dataset fingerprint; its saved mapping will be restored for the rerun.</small>
        </label>
      )}
      {!record.dataset_available && record.model_type === 'future_failure_forecast' && replacementDatasets.length === 0 && (
        <div className="records-alert records-alert-error">
          The original dataset is unavailable. Upload the same dataset version, then refresh this record to select it for rerunning.
        </div>
      )}

      {record.error_details && (
        <div className="records-alert records-alert-error">
          <strong>Failure details</strong>
          <p>{record.error_details}</p>
        </div>
      )}

      <div className="records-detail-grid">
        <DetailSection title="Experiment overview">
          <DetailItem label="Record ID" value={record.record_id} />
          <DetailItem label="Training job" value={record.training_job_id} />
          <DetailItem label="Model" value={`${record.model_name}${record.model_version ? ` · v${record.model_version}` : ''}`} />
          <DetailItem label="Dataset" value={record.dataset_name ?? 'Unavailable'} />
          <DetailItem label="Target column" value={record.target_column ?? 'Unavailable'} />
          <DetailItem label="Training date" value={formatDate(record.created_at)} />
          <DetailItem label="Started" value={formatDate(record.started_at)} />
          <DetailItem label="Completed" value={formatDate(record.completed_at)} />
          <DetailItem label="Duration" value={formatDuration(record.duration_seconds)} />
          <DetailItem label="Parent record" value={record.parent_record_id ? `REC-${String(record.parent_record_id).padStart(6, '0')}` : '—'} />
        </DetailSection>

        <DetailSection title="Dataset configuration">
          <DetailItem label="Dataset rows" value={record.dataset_row_count?.toLocaleString() ?? 'Unavailable'} />
          <DetailItem label="Dataset columns" value={record.dataset_feature_count?.toLocaleString() ?? 'Unavailable'} />
          <DetailItem label="Dataset reference" value={record.dataset_id ? `Dataset ${record.dataset_id}` : 'Unavailable'} />
          <DetailItem label="Selected input features" value={record.selected_features.length ? record.selected_features.join(', ') : 'Unavailable'} />
          <JsonBlock title="Applied mapping" value={record.feature_mapping} />
          <JsonBlock title="Preprocessing" value={record.preprocessing_config} />
        </DetailSection>

        <DetailSection title="Model and training configuration">
          <JsonBlock title="Algorithm parameters" value={record.model_parameters} />
          <JsonBlock title="Training settings" value={record.training_config} />
        </DetailSection>

        <DetailSection title="Evaluation metrics">
          <JsonBlock title="Stored evaluation results" value={record.evaluation_metrics} />
        </DetailSection>

        <DetailSection title="Predictive maintenance results">
          <JsonBlock title="Original results" value={record.prediction_results} />
        </DetailSection>

        <DetailSection title="Training logs">
          {record.logs.length ? (
            <ol className="records-log-list">
              {record.logs.map((log, index) => (
                <li key={`${log.at ?? 'log'}-${index}`}>
                  <time>{formatDate(log.at ?? null)}</time>
                  <span className={`records-log-${log.level ?? 'info'}`}>{log.message ?? 'Training event'}</span>
                </li>
              ))}
            </ol>
          ) : <p className="records-muted">No training logs were captured.</p>}
        </DetailSection>
      </div>
    </section>
  )
}

function DetailSection({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section className="records-detail-card">
      <h3>{title}</h3>
      {children}
    </section>
  )
}

function DetailItem({ label, value }: { label: string; value: string }) {
  return (
    <div className="records-detail-item">
      <span>{label}</span>
      <strong>{value}</strong>
    </div>
  )
}

function JsonBlock({ title, value }: { title: string; value: unknown }) {
  return (
    <details className="records-json-block">
      <summary>{title}</summary>
      <pre>{pretty(value)}</pre>
    </details>
  )
}

function ComparisonPanel({ comparison, onClose }: { comparison: Comparison; onClose: () => void }) {
  return (
    <section className="records-comparison" aria-label="Experiment comparison">
      <div className="records-comparison-heading">
        <div>
          <p className="eyebrow">Experiment comparison</p>
          <h2>{comparison.records.length} selected records</h2>
        </div>
        <button type="button" className="records-icon-button" aria-label="Close comparison" onClick={onClose}>×</button>
      </div>
      <p className={comparison.compatible ? 'records-comparison-message' : 'records-comparison-message warning'}>
        {comparison.message}
      </p>
      <div className="records-comparison-records">
        {comparison.records.map((record) => (
          <article key={record.id}>
            <strong>{record.experiment_name}</strong>
            <span>{record.record_id} · {formatLabel(record.model_type)}</span>
            <span>{record.dataset_name ?? 'Dataset unavailable'} · target: {record.target_column ?? 'Unavailable'}</span>
            <span>{record.selected_features.length} input features</span>
          </article>
        ))}
      </div>
      {comparison.compatible && comparison.metrics.length > 0 ? (
        <div className="records-table-wrap">
          <table className="records-table records-comparison-table">
            <thead>
              <tr>
                <th>Metric</th>
                {comparison.records.map((record) => <th key={record.id}>{record.record_id}</th>)}
              </tr>
            </thead>
            <tbody>
              {comparison.metrics.map((metric) => (
                <tr key={metric.name}>
                  <td>{formatLabel(metric.name)}</td>
                  {comparison.records.map((record) => {
                    const value = metric.values.find((item) => item.record_id === record.id)?.value
                    return <td key={record.id}>{value === undefined ? '—' : value.toFixed(4)}</td>
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : (
        <p className="records-muted">
          {comparison.compatible
            ? 'No common numeric evaluation metrics are available.'
            : 'Configuration differences are shown above; no metric values are compared.'}
        </p>
      )}
    </section>
  )
}

export default RecordsPage
