
import { useEffect, useState } from "react";
import axios from "axios";
import { motion, AnimatePresence } from "framer-motion";
import {
  Activity,
  BrainCircuit,
  ChartNoAxesCombined,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  CircleHelp,
  CloudUpload,
  Database,
  Download,
  FileBarChart,
  FileSpreadsheet,
  FlaskConical,
  Gauge,
  LayoutDashboard,
  MessageCircle,
  MoreHorizontal,
  Search,
  Send,
  Settings,
  ShieldCheck,
  Sparkles,
  Target,
  TrendingUp,
  X,
  Zap,
  Bot,
  User,
  Paperclip,
  ArrowUpRight
} from "lucide-react";
import {
  ResponsiveContainer,
  CartesianGrid,
  XAxis,
  YAxis,
  Tooltip,
  BarChart,
  Bar
} from "recharts";

const API = "http://127.0.0.1:8000";

const navGroups = [
  {
    title: "WORKSPACE",
    items: [
      { label: "Overview", icon: LayoutDashboard },
      { label: "Experiments", icon: FlaskConical },
      { label: "Explainability", icon: ChartNoAxesCombined },
      { label: "AI Assistant", icon: MessageCircle }
    ]
  },
  {
    title: "MANAGE",
    items: [
      { label: "Datasets", icon: Database },
      { label: "Stage Inspector", icon: FileSpreadsheet },
      { label: "Reports", icon: FileBarChart }
    ]
  }
];

function Sidebar({ active, setActive, collapsed, setCollapsed }) {
  return (
    <aside className={`sidebar ${collapsed ? "sidebar-collapsed" : ""}`}>
      <div className="brand">
        <div className="brand-mark">
          <BrainCircuit size={23} />
        </div>

        {!collapsed && (
          <div className="brand-name">
            GraphOptix
          </div>
        )}

        <button
          className="collapse-btn"
          onClick={() => setCollapsed(!collapsed)}
        >
          {collapsed
            ? <ChevronRight size={16} />
            : <ChevronLeft size={16} />}
        </button>
      </div>

      <div className="workspace-switch">
        <div className="workspace-icon">A</div>

        {!collapsed && (
          <>
            <div className="workspace-text">
              <strong>Personal workspace</strong>
              <small>Free workspace</small>
            </div>
            <ChevronDown size={15} />
          </>
        )}
      </div>

      {navGroups.map(group => (
        <div className="nav-group" key={group.title}>
          {!collapsed && (
            <div className="nav-label">{group.title}</div>
          )}

          {group.items.map(({ label, icon: Icon }) => (
            <button
              key={label}
              className={`nav-item ${active === label ? "active" : ""}`}
              onClick={() => setActive(label)}
              title={collapsed ? label : ""}
            >
              <Icon size={18} strokeWidth={1.8} />
              {!collapsed && <span>{label}</span>}

              {!collapsed && label === "AI Assistant" && (
                <span className="nav-new">AI</span>
              )}
            </button>
          ))}
        </div>
      ))}

      <div className="sidebar-bottom">
        <div className="usage-card">
          <div className="usage-icon">
            <Zap size={16} />
          </div>

          {!collapsed && (
            <div>
              <strong>AI workspace</strong>
              <small>Your data science lab</small>
            </div>
          )}
        </div>

        <button className="nav-item">
          <Settings size={18} />
          {!collapsed && <span>Settings</span>}
        </button>

        <button className="nav-item">
          <CircleHelp size={18} />
          {!collapsed && <span>Help & support</span>}
        </button>

        <div className="profile">
          <div className="avatar">A</div>

          {!collapsed && (
            <div className="profile-text">
              <strong>Workspace owner</strong>
              <small>Personal account</small>
            </div>
          )}

          {!collapsed && <MoreHorizontal size={18} />}
        </div>
      </div>
    </aside>
  );
}

function Topbar({ active }) {
  return (
    <header className="topbar">
      <div className="breadcrumbs">
        <span>Workspace</span>
        <span className="crumb-slash">/</span>
        <strong>{active}</strong>
      </div>

      <div className="topbar-actions">
        <div className="search-box">
          <Search size={16} />
          <span>Search anything...</span>
          <kbd>⌘ K</kbd>
        </div>

        <div className="online-status">
          <span /> API status
        </div>

        <button className="top-icon" title="Help">
          <CircleHelp size={18} />
        </button>

        <button className="top-avatar">A</button>
      </div>
    </header>
  );
}

function MetricCard({ item, index }) {
  const Icon = item.icon;

  return (
    <motion.div
      className="metric-card"
      initial={{ opacity: 0, y: 18 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ delay: index * 0.08, duration: 0.4 }}
      whileHover={{
        y: -4,
        boxShadow: "0 14px 35px rgba(46,50,90,.08)"
      }}
    >
      <div className="metric-top">
        <div className={`metric-icon ${item.color}`}>
          <Icon size={19} />
        </div>

        <button className="more-btn">
          <MoreHorizontal size={19} />
        </button>
      </div>

      <div className="metric-label">{item.label}</div>
      <div className="metric-value">{item.value}</div>
      <div className="metric-detail">{item.detail}</div>
    </motion.div>
  );
}

function PageTitle({ eyebrow, title, description }) {
  return (
    <div className="page-title">
      <div className="eyebrow muted">{eyebrow}</div>
      <h1>{title}</h1>
      <p>{description}</p>
    </div>
  );
}

function EmptyState({ title, description, icon: Icon = Activity }) {
  return (
    <div className="empty-state">
      <Icon size={30} />
      <h3>{title}</h3>
      <p>{description}</p>
    </div>
  );
}

function Dashboard({
  setActive,
  onChat,
  metricsData = [],
  experimentsData = [],
  featuresData = [],
  runId,
  optimizationMetric = "rmse"
}) {
  const higherIsBetter = [
    "accuracy",
    "f1",
    "precision",
    "recall",
    "roc_auc",
    "r2"
  ].some(metric => optimizationMetric.toLowerCase().includes(metric));

  const validExperiments = experimentsData.filter(
    item => Number.isFinite(item.score)
  );

  const bestExperiment = validExperiments.length
    ? validExperiments.reduce((best, current) =>
        higherIsBetter
          ? current.score > best.score ? current : best
          : current.score < best.score ? current : best
      )
    : null;

  const bestModel = metricsData.find(
    item => item.label.toLowerCase().includes("best model")
  );

  return (
    <div className="page-content">
      <motion.section
        className="welcome-banner"
        initial={{ opacity: 0, y: 15 }}
        animate={{ opacity: 1, y: 0 }}
      >
        <div className="welcome-copy">
          <div className="eyebrow">
            <Sparkles size={13} /> YOUR INTELLIGENT ML WORKSPACE
          </div>

          <h1>
            Make data work<br />
            <span>smarter for you.</span>
          </h1>

          <p>
            Your AI data science team is ready. Explore experiments,
            uncover patterns and turn raw data into meaningful insights.
          </p>

          <div className="welcome-buttons">
            <button
              className="primary-btn"
              onClick={() => setActive("Datasets")}
            >
              <CloudUpload size={17} />
              Upload dataset
              <ArrowUpRight size={15} />
            </button>

            <button className="glass-btn" onClick={onChat}>
              <Sparkles size={16} /> Ask your AI scientist
            </button>
          </div>
        </div>

        <div className="welcome-art">
          <div className="orb orb-one" />
          <div className="orb orb-two" />

          <div className="orb-core">
            <BrainCircuit size={65} strokeWidth={1.2} />
          </div>

          <div className="floating-chip chip-one">
            <Activity size={14} /> Intelligence
          </div>

          <div className="floating-chip chip-two">
            <Zap size={14} /> Automation
          </div>

          <div className="floating-chip chip-three">
            <ChartNoAxesCombined size={14} /> Insights
          </div>
        </div>

        <div className="banner-decoration" />
      </motion.section>

      <div className="section-heading">
        <div>
          <div className="eyebrow muted">PERFORMANCE SNAPSHOT</div>
          <h2>Your experiment at a glance</h2>
          <p>Latest completed run · {runId || "No run loaded"}</p>
        </div>

        <button
          className="subtle-btn"
          onClick={() => setActive("Experiments")}
        >
          View experiment <ArrowUpRight size={15} />
        </button>
      </div>

      {metricsData.length > 0 ? (
        <div className="metrics-grid">
          {metricsData.map((item, index) => (
            <MetricCard
              key={item.label}
              item={item}
              index={index}
            />
          ))}
        </div>
      ) : (
        <EmptyState
          icon={Gauge}
          title="No completed experiment yet"
          description="Upload a dataset and run AutoML to see your model performance here."
        />
      )}

      <div className="charts-grid">
        <motion.section
          className="panel chart-panel"
          initial={{ opacity: 0, y: 15 }}
          animate={{ opacity: 1, y: 0 }}
        >
          <div className="panel-heading">
            <div>
              <h3>Optimization round history</h3>
              <p>
                Cross-validation {optimizationMetric} by round ·{" "}
                {higherIsBetter ? "higher is better" : "lower is better"}
              </p>
            </div>

            <button className="more-btn">
              <MoreHorizontal size={19} />
            </button>
          </div>

          <div className="chart-legend">
            <span className="legend-dot purple" />
            CV {optimizationMetric.toUpperCase()}
            <span className="chart-note">From experiment history</span>
          </div>

          {validExperiments.length > 0 ? (
            <div className="chart-wrap">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart
                  data={validExperiments}
                  layout="vertical"
                  margin={{
                    left: 8,
                    right: 22,
                    top: 5,
                    bottom: 5
                  }}
                >
                  <CartesianGrid
                    stroke="#EEF0F6"
                    horizontal={false}
                  />

                  <XAxis
                    type="number"
                    domain={[0, "auto"]}
                    tick={{
                      fill: "#9699AA",
                      fontSize: 11
                    }}
                    axisLine={false}
                    tickLine={false}
                  />

                  <YAxis
                    type="category"
                    dataKey="model"
                    width={115}
                    tick={{
                      fill: "#62667B",
                      fontSize: 10
                    }}
                    axisLine={false}
                    tickLine={false}
                  />

                  <Tooltip
                    cursor={{ fill: "#F6F5FF" }}
                    contentStyle={{
                      border: "1px solid #ECEBF6",
                      borderRadius: 12,
                      fontSize: 12
                    }}
                    formatter={value => [
                      Number(value).toFixed(4),
                      `CV ${optimizationMetric}`
                    ]}
                  />

                  <Bar
                    dataKey="score"
                    fill="#7565E8"
                    radius={[0, 7, 7, 0]}
                    barSize={19}
                  />
                </BarChart>
              </ResponsiveContainer>
            </div>
          ) : (
            <EmptyState
              icon={FlaskConical}
              title="No optimization history"
              description="Your model comparison graph will appear after an AutoML run."
            />
          )}

          <div className="chart-footer">
            <span>
              <ShieldCheck size={14} />
              Best model: {bestModel?.value ?? "—"}
            </span>

            <span>
              Best CV {optimizationMetric}:{" "}
              {bestExperiment?.score?.toFixed?.(4) ?? "—"}
            </span>
          </div>
        </motion.section>

        <motion.section
          className="panel chart-panel"
          initial={{ opacity: 0, y: 15 }}
          animate={{ opacity: 1, y: 0 }}
        >
          <div className="panel-heading">
            <div>
              <h3>Feature importance</h3>
              <p>Mean absolute SHAP values</p>
            </div>

            <button className="more-btn">
              <MoreHorizontal size={19} />
            </button>
          </div>

          <div className="chart-legend">
            <span className="legend-dot mint" />
            SHAP impact
            <span className="chart-note">From explainability report</span>
          </div>

          {featuresData.length > 0 ? (
            <div className="chart-wrap">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart
                  data={featuresData}
                  layout="vertical"
                  margin={{
                    left: 5,
                    right: 15,
                    top: 5,
                    bottom: 5
                  }}
                >
                  <CartesianGrid
                    stroke="#EEF0F6"
                    horizontal={false}
                  />

                  <XAxis
                    type="number"
                    tick={{
                      fill: "#9699AA",
                      fontSize: 10
                    }}
                    axisLine={false}
                    tickLine={false}
                  />

                  <YAxis
                    type="category"
                    dataKey="name"
                    width={105}
                    tick={{
                      fill: "#9699AA",
                      fontSize: 10
                    }}
                    axisLine={false}
                    tickLine={false}
                  />

                  <Tooltip
                    contentStyle={{
                      border: "1px solid #ECEBF6",
                      borderRadius: 12,
                      fontSize: 12
                    }}
                    formatter={value => Number(value).toFixed(5)}
                  />

                  <Bar
                    dataKey="value"
                    fill="#43B897"
                    radius={[0, 6, 6, 0]}
                    barSize={22}
                  />
                </BarChart>
              </ResponsiveContainer>
            </div>
          ) : (
            <EmptyState
              icon={Activity}
              title="SHAP results not available"
              description="Feature importance will appear here when explainability results are available."
            />
          )}

          <div className="chart-footer">
            <span>
              <TrendingUp size={14} />
              Top feature: {featuresData[0]?.name ?? "—"}
            </span>

            <span>
              SHAP: {featuresData[0]?.value?.toFixed?.(4) ?? "—"}
            </span>
          </div>
        </motion.section>
      </div>

      <div className="bottom-grid">
        <section className="panel experiment-panel">
          <div className="panel-heading">
            <div>
              <h3>Recent optimization rounds</h3>
              <p>Latest AutoML experiment history</p>
            </div>

            <button
              className="text-link"
              onClick={() => setActive("Experiments")}
            >
              View all <ArrowUpRight size={14} />
            </button>
          </div>

          {validExperiments.length > 0 ? (
            validExperiments.map((row, index) => {
              const isBest = row === bestExperiment || row.isBest;

              return (
                <div
                  className="experiment-row"
                  key={`${row.model}-${index}`}
                >
                  <div className="experiment-model-icon">
                    <BrainCircuit size={21} />
                  </div>

                  <div className="experiment-info">
                    <strong>{row.model}</strong>
                    <span>Optimization round {index + 1}</span>
                  </div>

                  <span className={isBest ? "status-pill" : "neutral-pill"}>
                    {isBest ? "Best round" : "Compared"}
                  </span>

                  <strong className="experiment-score">
                    {row.score.toFixed(4)}
                  </strong>
                </div>
              );
            })
          ) : (
            <EmptyState
              icon={FlaskConical}
              title="No rounds available"
              description="Run AutoML to populate your experiment history."
            />
          )}
        </section>

        <section className="insight-card">
          <div className="insight-icon">
            <Sparkles size={20} />
          </div>

          <div className="eyebrow">AI-GENERATED INSIGHT</div>

          <h3>
            {featuresData[0]?.name ?? "Feature"} has the largest average SHAP impact.
          </h3>

          <p>
            SHAP describes how the model uses features in its predictions.
            It does not establish causation. Interpret these findings in
            the context of your dataset and its test performance.
          </p>

          <button
            className="insight-link"
            onClick={() => setActive("Explainability")}
          >
            Explore explainability <ArrowUpRight size={15} />
          </button>
        </section>
      </div>

      <div className="disclaimer">
        <ShieldCheck size={14} />
        Model results are experimental and should be validated before real-world use.
      </div>
    </div>
  );
}

function Experiments({
  metricsData = [],
  experimentsData = [],
  runId,
  optimizationMetric = "rmse"
}) {
  const higherIsBetter = [
    "accuracy",
    "f1",
    "precision",
    "recall",
    "roc_auc",
    "r2"
  ].some(metric => optimizationMetric.toLowerCase().includes(metric));

  const validExperiments = experimentsData.filter(
    item => Number.isFinite(item.score)
  );

  const bestExperiment = validExperiments.length
    ? validExperiments.reduce((best, current) =>
        higherIsBetter
          ? current.score > best.score ? current : best
          : current.score < best.score ? current : best
      )
    : null;

  return (
    <div className="page-content">
      <PageTitle
        eyebrow="MODEL LAB"
        title="Experiments"
        description="Compare model candidates and inspect optimization results."
      />

      {metricsData.length > 0 && (
        <div className="metrics-grid">
          {metricsData.map((item, index) => (
            <MetricCard
              key={item.label}
              item={item}
              index={index}
            />
          ))}
        </div>
      )}

      <section className="panel table-panel">
        <div className="panel-heading">
          <div>
            <h3>Optimization rounds</h3>
            <p>
              Run {runId || "No run loaded"} · Optimization history
            </p>
          </div>

          {validExperiments.length > 0 && (
            <span className="status-pill">
              <span /> Completed
            </span>
          )}
        </div>

        {validExperiments.length > 0 ? (
          <div className="table-scroll">
            <table>
              <thead>
                <tr>
                  <th>MODEL / ROUND</th>
                  <th>CV {optimizationMetric.toUpperCase()}</th>
                  <th>STATUS</th>
                </tr>
              </thead>

              <tbody>
                {validExperiments.map((row, index) => (
                  <tr key={`${row.model}-${index}`}>
                    <td>
                      <strong>{row.model}</strong>
                    </td>

                    <td>{row.score.toFixed(4)}</td>

                    <td>
                      {row.isBest || row === bestExperiment
                        ? (
                          <span className="status-pill">
                            <span /> Best model
                          </span>
                        )
                        : (
                          <span className="neutral-pill">
                            Compared
                          </span>
                        )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <EmptyState
            icon={BrainCircuit}
            title="No experiments available"
            description="Upload a dataset and run AutoML to see model comparisons here."
          />
        )}

        <p className="table-footnote">
          This history contains the best candidate from each optimization
          round, not every model trial.
        </p>
      </section>
    </div>
  );
}

function Explainability({
  featuresData = [],
  explainer = "SHAP"
}) {
  return (
    <div className="page-content">
      <PageTitle
        eyebrow="MODEL TRANSPARENCY"
        title="Explainability"
        description="Understand which features influence the trained model's predictions."
      />

      <section className="panel chart-panel wide-panel">
        <div className="panel-heading">
          <div>
            <h3>Global feature importance</h3>
            <p>Mean absolute SHAP values · {explainer}</p>
          </div>

          <span className="neutral-pill">SHAP report</span>
        </div>

        {featuresData.length > 0 ? (
          <div className="large-chart">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={featuresData}
                layout="vertical"
                margin={{
                  top: 15,
                  right: 25,
                  left: 25,
                  bottom: 5
                }}
              >
                <CartesianGrid
                  stroke="#EEF0F6"
                  horizontal={false}
                />

                <XAxis
                  type="number"
                  tick={{
                    fill: "#777B8F",
                    fontSize: 12
                  }}
                  axisLine={false}
                  tickLine={false}
                />

                <YAxis
                  type="category"
                  dataKey="name"
                  width={135}
                  tick={{
                    fill: "#9699AA",
                    fontSize: 11
                  }}
                  axisLine={false}
                  tickLine={false}
                />

                <Tooltip
                  contentStyle={{
                    borderRadius: 12,
                    border: "1px solid #ECEBF6"
                  }}
                  formatter={value => Number(value).toFixed(5)}
                />

                <Bar
                  dataKey="value"
                  fill="#7565E8"
                  radius={[0, 7, 7, 0]}
                  barSize={25}
                />
              </BarChart>
            </ResponsiveContainer>
          </div>
        ) : (
          <EmptyState
            icon={Activity}
            title="SHAP results not available"
            description="Run a workflow with explainability enabled to view feature importance."
          />
        )}
      </section>

      <div className="insight-card explain-note">
        <Sparkles size={20} />

        <h3>How to interpret this</h3>

        <p>
          Higher mean absolute SHAP values indicate a larger average
          contribution to model predictions. They describe model behaviour,
          not causation, and should be interpreted alongside test performance.
        </p>
      </div>
    </div>
  );
}


function Datasets({
  setActive,
  progress,
  setProgress
}) {
  const [file, setFile] = useState(null);
  const [target, setTarget] = useState("");
  const [uploading, setUploading] = useState(false);
  const [message, setMessage] = useState("");
  const [userObjective, setUserObjective] = useState("");
  const [uploadedFilename, setUploadedFilename] = useState("");
  const [preview, setPreview] = useState(null);
  const [keepColumns, setKeepColumns] = useState([]);
  const [missingColumns, setMissingColumns] = useState([]);
  const [missingStrategy, setMissingStrategy] = useState("keep");
  const [removeDuplicates, setRemoveDuplicates] = useState(true);
  const [cleaning, setCleaning] = useState(false);
  const [cleaned, setCleaned] = useState(null);

  async function uploadForCleaning() {
    if (!file) {
      setMessage("Choose a dataset first.");
      return;
    }
    setUploading(true);
    setMessage("Uploading dataset and preparing preview...");
    setPreview(null);
    setCleaned(null);
    setUploadedFilename("");
    try {
      const form = new FormData();
      form.append("file", file);
      const uploaded = await axios.post(`${API}/upload`, form);
      const filename = uploaded.data.filename;
      const response = await axios.get(`${API}/datasets/${encodeURIComponent(filename)}/preview`);
      setUploadedFilename(filename);
      setPreview(response.data);
      setKeepColumns(response.data.columns || []);
      setMissingColumns(response.data.columns || []);
      setMessage(`Dataset loaded · ${response.data.total_rows.toLocaleString()} rows · ${response.data.columns.length} columns`);
    } catch (error) {
      setMessage(error.response?.data?.detail || "Could not upload or preview the dataset.");
    } finally {
      setUploading(false);
    }
  }

  async function applyCleaning() {
    if (!uploadedFilename || !preview) return;
    if (!keepColumns.length) {
      setMessage("Keep at least one column.");
      return;
    }
    setCleaning(true);
    setMessage("Applying cleaning operations...");
    try {
      const response = await axios.post(
        `${API}/datasets/${encodeURIComponent(uploadedFilename)}/clean`,
        {
          keep_columns: keepColumns,
          missing_columns: missingColumns.filter(column => keepColumns.includes(column)),
          missing_strategy: missingStrategy,
          remove_duplicates: removeDuplicates
        }
      );
      setCleaned(response.data);
      setMessage("Cleaning complete. Download the cleaned CSV or run AutoML on it.");
    } catch (error) {
      setMessage(error.response?.data?.detail || "Could not clean the dataset.");
    } finally {
      setCleaning(false);
    }
  }

  async function runAutoML() {
    if (!uploadedFilename || !target.trim()) {
      setMessage("Load a dataset and enter the target column.");
      return;
    }
    const runFilename = cleaned?.cleaned_filename || uploadedFilename;
    setUploading(true);
    setProgress(null);
    setMessage("Starting AutoML with the selected dataset...");
    try {
      const run = await axios.post(`${API}/run`, {
        filename: runFilename,
        target_column: target.trim(),
        user_objective: userObjective.trim() || null
      });

      // Persist active run ID across browser refreshes
      localStorage.setItem(
        "autodatascientist_active_run_id",
        run.data.run_id
      );

      setProgress({
        run_id: run.data.run_id,
        status: run.data.status,
        progress_percent: 0,
        current_stage: null,
        eta_seconds: null,
        stages: []
      });

      setMessage(
        `Workflow started · Run ID: ${run.data.run_id} · Using ${
          cleaned ? "cleaned" : "original"
        } dataset`
      );

    } catch (error) {
      setMessage(
        error.response?.data?.detail || "Could not start AutoML."
      );
    } finally {
      setUploading(false);
    }
  }

  function formatTime(seconds) {
    if (seconds === null || seconds === undefined) return "Calculating...";
    if (seconds < 60) return `${Math.ceil(seconds)} sec`;
    return `${Math.floor(seconds / 60)} min ${Math.ceil(seconds % 60)} sec`;
  }

  const stageLabels = {
    dataset_intelligence: "Dataset Intelligence",
    data_cleaning: "Data Cleaning",
    eda: "Exploratory Data Analysis",
    feature_engineering: "Feature Engineering",
    strategy_generation: "Model Strategy Generation",
    optimization: "Model Optimization",
    experiment_management: "Experiment Management",
    review: "Model Review",
    prepare_next_round: "Preparing Next Round",
    model_evaluation: "Model Evaluation",
    shap_explainability: "SHAP Explainability"
  };

  function toggleColumn(column, checked) {
    setKeepColumns(current => checked ? [...current, column] : current.filter(item => item !== column));
  }
  function toggleMissingColumn(column, checked) {
    setMissingColumns(current => checked ? [...current, column] : current.filter(item => item !== column));
  }

  return (
    <div className="page-content">
      <PageTitle
        eyebrow="DATA MANAGEMENT"
        title="Your datasets"
        description="Upload, inspect and clean your dataset before running the autonomous ML workflow."
      />

      <section className="panel upload-panel">
        <div className="upload-drop">
          <input
            id="dataset-input"
            type="file"
            accept=".csv,.xlsx,.xls"
            onChange={event => {
              setFile(event.target.files?.[0] || null);
              setPreview(null);
              setCleaned(null);
              setUploadedFilename("");
            }}
          />
          <div className="upload-cloud"><CloudUpload size={31} /></div>
          <h3>{file ? file.name : "Choose your dataset"}</h3>
          <p>{file ? `${(file.size / 1024).toFixed(1)} KB · Ready to upload` : "CSV, XLSX or XLS files are supported"}</p>
          <span>Maximum file size: 50 MB</span>
          <button className="secondary-btn" onClick={() => document.getElementById("dataset-input")?.click()}>Browse files</button>
        </div>

        <button className="primary-btn run-btn" disabled={uploading || !file} onClick={uploadForCleaning}>
          {uploading ? <Activity className="spin" size={17} /> : <Database size={17} />}
          {uploading ? "Please wait..." : "Upload & inspect dataset"}
        </button>
        {uploadedFilename && <p className="api-message">Uploaded file: {uploadedFilename}</p>}
        {message && <p className="api-message">{message}</p>}
      </section>

      {preview && (
        <section className="panel" style={{ marginTop: 20 }}>
          <div className="panel-heading">
            <div>
              <h3>Interactive data cleaning</h3>
              <p>Choose columns, handle missing values and remove duplicate rows. Your original upload stays unchanged.</p>
            </div>
            <span className="neutral-pill">{preview.total_rows?.toLocaleString()} rows · {preview.columns?.length} columns</span>
          </div>

          <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(150px, 1fr))", gap: 10, marginBottom: 18 }}>
            <div className="metric-card"><div className="metric-label">Missing values detected</div><div className="metric-value">{preview.missing_values?.toLocaleString() ?? "—"}</div></div>
            <div className="metric-card"><div className="metric-label">Duplicate rows detected</div><div className="metric-value">{preview.duplicate_rows?.toLocaleString() ?? "—"}</div></div>
            <div className="metric-card"><div className="metric-label">Dataset columns</div><div className="metric-value">{preview.total_columns ?? preview.columns.length}</div></div>
          </div>
          <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(190px, 1fr))", gap: 8, marginBottom: 18 }}>
            {Object.entries(preview.missing_by_column || {}).filter(([, count]) => count > 0).map(([column, count]) => (
              <div key={column} style={{ display: "flex", justifyContent: "space-between", gap: 8, fontSize: 12, padding: "8px 10px", background: "#f7f7fb", borderRadius: 8 }}>
                <span>{column}</span><strong>{count.toLocaleString()} missing</strong>
              </div>
            ))}
          </div>
          <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(230px, 1fr))", gap: 18 }}>
            <div>
              <div className="field-label">Columns to keep</div>
              <div style={{ maxHeight: 220, overflowY: "auto", border: "1px solid #e8e9f0", borderRadius: 10, padding: 10 }}>
                {preview.columns.map(column => (
                  <label key={column} style={{ display: "flex", gap: 8, alignItems: "center", padding: "5px 0", fontSize: 12 }}>
                    <input type="checkbox" checked={keepColumns.includes(column)} onChange={event => toggleColumn(column, event.target.checked)} />
                    <span>{column}</span>
                  </label>
                ))}
              </div>
              <small>{keepColumns.length} of {preview.columns.length} columns selected</small>
            </div>

            <div>
              <div className="field-label">Missing-value treatment</div>
              <select className="text-field" value={missingStrategy} onChange={event => setMissingStrategy(event.target.value)}>
                <option value="keep">Keep missing values</option>
                <option value="drop_rows">Drop rows missing selected values</option>
                <option value="mean">Fill with mean (numeric only)</option>
                <option value="median">Fill with median (numeric only)</option>
                <option value="mode">Fill with mode</option>
                <option value="zero">Fill with 0</option>
                <option value="unknown">Fill with “Unknown”</option>
              </select>
              <div className="field-label" style={{ marginTop: 14 }}>Apply missing-value treatment to</div>
              <div style={{ maxHeight: 160, overflowY: "auto", border: "1px solid #e8e9f0", borderRadius: 10, padding: 10 }}>
                {preview.columns.map(column => (
                  <label key={column} style={{ display: "flex", gap: 8, alignItems: "center", padding: "5px 0", fontSize: 12, opacity: keepColumns.includes(column) ? 1 : 0.45 }}>
                    <input type="checkbox" disabled={!keepColumns.includes(column)} checked={missingColumns.includes(column)} onChange={event => toggleMissingColumn(column, event.target.checked)} />
                    <span>{column}</span>
                  </label>
                ))}
              </div>
            </div>
          </div>

          <label style={{ display: "flex", gap: 9, alignItems: "center", marginTop: 18, fontSize: 13 }}>
            <input type="checkbox" checked={removeDuplicates} onChange={event => setRemoveDuplicates(event.target.checked)} />
            Remove duplicate rows
          </label>

          <div style={{ display: "flex", gap: 10, flexWrap: "wrap", marginTop: 18 }}>
            <button className="primary-btn" disabled={cleaning} onClick={applyCleaning}>
              {cleaning ? <Activity className="spin" size={16} /> : <Sparkles size={16} />}
              {cleaning ? "Cleaning..." : "Apply cleaning"}
            </button>
            {cleaned && <a className="download-link" href={`${API}${cleaned.download_url}`}><Download size={16} /> Download cleaned CSV</a>}
          </div>

          {cleaned && (
            <div style={{ marginTop: 22 }}>
              <div className="panel-heading">
                <div>
                  <h3>Cleaning impact report</h3>
                  <p>Before-and-after comparison for this cleaning operation.</p>
                </div>
                <span className="status-pill">Cleaning complete</span>
              </div>
              <div className="metrics-grid" style={{ marginTop: 14 }}>
                {[
                  ["Rows before", cleaned.original_rows?.toLocaleString()],
                  ["Rows after", cleaned.cleaned_rows?.toLocaleString()],
                  ["Rows removed", cleaned.rows_removed?.toLocaleString()],
                  ["Columns removed", cleaned.columns_removed?.toLocaleString()],
                  ["Duplicates found", cleaned.original_duplicate_rows?.toLocaleString()],
                  ["Duplicates removed", cleaned.duplicates_removed?.toLocaleString()],
                  ["Missing values before", cleaned.missing_values_before?.toLocaleString()],
                  ["Missing values resolved", cleaned.missing_values_resolved?.toLocaleString()],
                  ["Missing values remaining", cleaned.missing_values_after?.toLocaleString()]
                ].map(([label, value]) => (
                  <div className="metric-card" key={label}>
                    <div className="metric-label">{label}</div>
                    <div className="metric-value">{value ?? "—"}</div>
                  </div>
                ))}
              </div>
              <div style={{ marginTop: 16, padding: 14, border: "1px solid #e8e9f0", borderRadius: 12 }}>
                <strong style={{ fontSize: 13 }}>Remaining missing values by column</strong>
                {Object.entries(cleaned.missing_by_column_after || {}).filter(([, count]) => count > 0).length ? (
                  <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(190px, 1fr))", gap: 8, marginTop: 10 }}>
                    {Object.entries(cleaned.missing_by_column_after || {}).filter(([, count]) => count > 0).map(([column, count]) => (
                      <div key={column} style={{ display: "flex", justifyContent: "space-between", gap: 8, fontSize: 12, padding: "8px 10px", background: "#f7f7fb", borderRadius: 8 }}>
                        <span>{column}</span><strong>{count.toLocaleString()}</strong>
                      </div>
                    ))}
                  </div>
                ) : <p style={{ fontSize: 12, color: "#667085", marginTop: 8 }}>No missing values remain in the cleaned dataset.</p>}
              </div>
            </div>
          )}

          <div style={{ marginTop: 22 }}>
            <div className="panel-heading"><div><h3>Original dataset preview</h3><p>First 100 rows before cleaning.</p></div></div>
            <div style={{ overflowX: "auto" }}>
              <table style={{ width: "100%", borderCollapse: "collapse", fontSize: 12 }}>
                <thead><tr>{preview.columns.map(column => <th key={column} style={{ textAlign: "left", padding: 9, borderBottom: "1px solid #e8e9f0", whiteSpace: "nowrap" }}>{column}</th>)}</tr></thead>
                <tbody>{preview.rows.slice(0, 12).map((row, index) => <tr key={index}>{preview.columns.map(column => <td key={column} style={{ padding: 9, borderBottom: "1px solid #f0f1f5", whiteSpace: "nowrap" }}>{String(row[column] ?? "")}</td>)}</tr>)}</tbody>
              </table>
            </div>
          </div>

          <div style={{ marginTop: 20 }}>
            <label className="field-label" htmlFor="target-column">Target column for AutoML</label>
            <select id="target-column" className="text-field" value={target} onChange={event => setTarget(event.target.value)}>
              <option value="">Select target column</option>
              {(cleaned ? keepColumns : preview.columns).map(column => <option key={column} value={column}>{column}</option>)}
            </select>
            <label className="field-label" htmlFor="user-objective" style={{ marginTop: 12 }}>Optimization objective (optional)</label>
            <input id="user-objective" className="text-field" value={userObjective} onChange={event => setUserObjective(event.target.value)} placeholder="e.g. Maximize recall" />
            <button className="primary-btn run-btn" style={{ marginTop: 16 }} disabled={uploading || progress?.status === "running" || !target.trim()} onClick={runAutoML}>
              {uploading ? <Activity className="spin" size={17} /> : <Zap size={17} />}
              {uploading ? "Starting..." : `Run AutoML on ${cleaned ? "cleaned" : "original"} dataset`}
            </button>
          </div>
        </section>
      )}

      {progress && (
        <section className="panel workflow-progress-panel" style={{ marginTop: 20 }}>
          <div className="panel-heading">
            <div><h3>AutoML workflow progress</h3><p>Run ID: {progress.run_id}</p></div>
            <span className={progress.status === "completed" ? "status-pill" : progress.status === "failed" ? "error-pill" : "neutral-pill"}>{progress.status?.toUpperCase()}</span>
          </div>
          <div className="progress-meta">
            <strong>{progress.progress_percent ?? 0}% completed</strong>
            <span>{progress.status === "completed" ? "Finished" : progress.status === "failed" ? "Stopped" : `Estimated remaining: ${formatTime(progress.eta_seconds)}`}</span>
          </div>
          <div className="progress-track"><div className="progress-fill" style={{ width: `${progress.progress_percent ?? 0}%` }} /></div>
          <div className="current-stage"><Activity size={16} /><span>Current stage: <strong>{stageLabels[progress.current_stage] || progress.current_stage || "Waiting for workflow"}</strong></span></div>
          <div className="workflow-stage-list">
            {(progress.stages || []).map((stage, index) => {
              const status = stage.status || "pending";
              return (
                <div className="workflow-stage-row" key={`${stage.name}-${index}`}>
                  <div className={`stage-indicator ${status}`}>
                    {status === "completed" ? <ShieldCheck size={15} /> : status === "running" ? <Activity size={15} /> : status === "failed" ? <X size={15} /> : <span>{index + 1}</span>}
                  </div>
                  <div className="stage-details"><strong>{stageLabels[stage.name] || stage.name}</strong><small>{status === "running" ? "Currently executing..." : status === "completed" ? `Completed in ${formatTime(stage.duration_seconds)}` : status === "failed" ? "Execution failed" : status === "skipped" ? "Not required for this run" : "Waiting"}</small></div>
                  <span className={`stage-status ${status}`}>{status}</span>
                </div>
              );
            })}
          </div>
          {progress.error && <p className="api-message">Error: {progress.error}</p>}
          {progress.status === "completed" && <button className="primary-btn" onClick={() => setActive("Experiments")}>View experiment results <ArrowUpRight size={16} /></button>}
        </section>
      )}
    </div>
  );
}

function StageInspector({ runId }) {
  const [data, setData] = useState(null);
  const [selectedFile, setSelectedFile] = useState("");
  const [loading, setLoading] = useState(false);
  const [tableLoading, setTableLoading] = useState(false);
  const [error, setError] = useState("");
  const [tableError, setTableError] = useState("");
  const [tableData, setTableData] = useState(null);
  const [search, setSearch] = useState("");
  const [page, setPage] = useState(1);
  const [pageSize, setPageSize] = useState(20);

  useEffect(() => {
    let cancelled = false;
    async function loadStageData() {
      if (!runId) { setData(null); return; }
      setLoading(true);
      setError("");
      try {
        const response = await axios.get(`${API}/runs/${runId}/stages`);
        if (!cancelled) {
          setData(response.data);
          const firstPreview = Object.keys(response.data.previews || {})[0];
          setSelectedFile(current => current && response.data.previews?.[current] ? current : (firstPreview || ""));
        }
      } catch (requestError) {
        if (!cancelled) setError(requestError.response?.data?.detail || "Could not load stage outputs. Check the backend and run again if needed.");
      } finally {
        if (!cancelled) setLoading(false);
      }
    }
    loadStageData();
    return () => { cancelled = true; };
  }, [runId]);

  useEffect(() => {
    let cancelled = false;
    async function loadCsvPage() {
      if (!runId || !selectedFile) { setTableData(null); return; }
      setTableLoading(true);
      setTableError("");
      try {
        const response = await axios.get(`${API}/runs/${runId}/csv/${selectedFile}`, {
          params: { page, page_size: pageSize, search: search.trim() }
        });
        if (!cancelled) setTableData(response.data);
      } catch (requestError) {
        if (!cancelled) setTableError(requestError.response?.data?.detail || "Could not load this CSV page.");
      } finally {
        if (!cancelled) setTableLoading(false);
      }
    }
    const timer = setTimeout(loadCsvPage, 250);
    return () => { cancelled = true; clearTimeout(timer); };
  }, [runId, selectedFile, page, pageSize, search]);

  const previews = data?.previews || {};
  const reports = data?.reports || {};
  const artifacts = data?.artifacts || {};
  const profile = tableData?.profile || [];
  const totalPages = Math.max(1, Math.ceil((tableData?.total_rows || 0) / pageSize));

  function prettyLabel(value) {
    return value.replaceAll("_", " ").replace(/\b\w/g, letter => letter.toUpperCase());
  }

  function changeFile(value) {
    setSelectedFile(value);
    setPage(1);
    setSearch("");
  }

  return (
    <div className="page-content">
      <PageTitle eyebrow="PIPELINE TRANSPARENCY" title="Stage Inspector" description="Inspect intermediate datasets, stage reports and downloadable artifacts from your latest completed AutoML run." />
      {!runId ? (
        <section className="panel"><EmptyState icon={FileSpreadsheet} title="No completed run to inspect" description="Upload a dataset and complete an AutoML run. Its stage outputs will appear here." /></section>
      ) : <>
        <section className="panel" style={{ marginBottom: 20 }}>
          <div className="panel-heading">
            <div><h3>Run artifacts</h3><p>Run ID: {runId}</p></div>
            <a className="download-link" href={`${API}/runs/${runId}/bundle.zip`}><Download size={16} /> Download all</a>
          </div>
          {loading && <p className="api-message">Loading stage outputs...</p>}
          {error && <p className="api-message">{error}</p>}
          {!loading && !error && <div className="metrics-grid">
            <div className="metric-card"><div className="metric-label">CSV previews</div><div className="metric-value">{Object.keys(previews).length}</div></div>
            <div className="metric-card"><div className="metric-label">JSON reports</div><div className="metric-value">{Object.keys(reports).length}</div></div>
            <div className="metric-card"><div className="metric-label">Downloadable files</div><div className="metric-value">{Object.keys(artifacts).length}</div></div>
          </div>}
        </section>

        <section className="panel" style={{ marginBottom: 20 }}>
          <div className="panel-heading"><div><h3>CSV data preview</h3><p>Search the full dataset and navigate through every page.</p></div></div>
          {Object.keys(previews).length === 0 ? <EmptyState icon={Database} title="No CSV previews available" description="CSV artifacts will appear here when the workflow has generated them." /> : <>
            <div className="field-label">Select CSV file</div>
            <select className="text-field" value={selectedFile} onChange={event => changeFile(event.target.value)}>
              {Object.keys(previews).map(name => <option value={name} key={name}>{name}.csv</option>)}
            </select>
            <div style={{ display: "flex", gap: 12, alignItems: "center", marginTop: 14, flexWrap: "wrap" }}>
              <input className="text-field" style={{ flex: "1 1 240px", minWidth: 220 }} value={search} onChange={event => { setSearch(event.target.value); setPage(1); }} placeholder="Search across all columns..." />
              <select className="text-field" style={{ width: 145 }} value={pageSize} onChange={event => { setPageSize(Number(event.target.value)); setPage(1); }}>
                <option value={10}>10 rows/page</option><option value={20}>20 rows/page</option><option value={50}>50 rows/page</option><option value={100}>100 rows/page</option>
              </select>
            </div>
            {tableError && <p className="api-message">{tableError}</p>}
            {tableData && <>
              <div className="chart-footer" style={{ margin: "14px 0" }}>
                <span>{tableData.total_rows?.toLocaleString() ?? "—"} matching rows</span>
                <span>{tableData.columns?.length ?? 0} columns</span>
                <span>Page {tableData.page} of {totalPages}</span>
              </div>
              <div style={{ overflowX: "auto", width: "100%", opacity: tableLoading ? 0.55 : 1 }}>
                <table style={{ width: "100%", borderCollapse: "collapse", fontSize: 12 }}>
                  <thead><tr>{tableData.columns?.map(column => <th key={column} style={{ textAlign: "left", padding: 10, borderBottom: "1px solid #e8e9f0", whiteSpace: "nowrap" }}>{column}</th>)}</tr></thead>
                  <tbody>{tableData.rows?.map((row, index) => <tr key={`${page}-${index}`}>{tableData.columns?.map(column => <td key={column} title={String(row[column] ?? "")} style={{ padding: 10, borderBottom: "1px solid #f0f1f5", whiteSpace: "nowrap", maxWidth: 260, overflow: "hidden", textOverflow: "ellipsis" }}>{String(row[column] ?? "")}</td>)}</tr>)}</tbody>
                </table>
                {tableLoading && <p className="api-message">Loading rows...</p>}
                {!tableLoading && tableData.rows?.length === 0 && <p className="api-message">No rows match your search.</p>}
              </div>
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 12, marginTop: 16, flexWrap: "wrap" }}>
                <span style={{ fontSize: 12, color: "#85899a" }}>Showing {tableData.total_rows ? ((page - 1) * pageSize + 1).toLocaleString() : 0}–{Math.min(page * pageSize, tableData.total_rows || 0).toLocaleString()} of {(tableData.total_rows || 0).toLocaleString()}</span>
                <div style={{ display: "flex", gap: 8 }}>
                  <button className="secondary-btn" disabled={page <= 1 || tableLoading} onClick={() => setPage(value => Math.max(1, value - 1))}>Previous</button>
                  <button className="secondary-btn" disabled={page >= totalPages || tableLoading} onClick={() => setPage(value => Math.min(totalPages, value + 1))}>Next</button>
                </div>
              </div>
              <div style={{ marginTop: 22 }}>
                <div className="panel-heading"><div><h3>Column profiling</h3><p>Data types and quality indicators from the complete CSV.</p></div></div>
                <div style={{ overflowX: "auto" }}><table style={{ width: "100%", borderCollapse: "collapse", fontSize: 12 }}>
                  <thead><tr>{["Column", "Detected type", "Missing", "Unique values"].map(label => <th key={label} style={{ textAlign: "left", padding: 10, borderBottom: "1px solid #e8e9f0" }}>{label}</th>)}</tr></thead>
                  <tbody>{profile.map(item => <tr key={item.name}><td style={{ padding: 10, borderBottom: "1px solid #f0f1f5" }}>{item.name}</td><td style={{ padding: 10, borderBottom: "1px solid #f0f1f5" }}>{item.dtype}</td><td style={{ padding: 10, borderBottom: "1px solid #f0f1f5" }}>{item.missing_count?.toLocaleString()} ({item.missing_percent}%)</td><td style={{ padding: 10, borderBottom: "1px solid #f0f1f5" }}>{item.unique_count?.toLocaleString()}</td></tr>)}</tbody>
                </table></div>
              </div>
            </>}
            {artifacts[selectedFile] && <a className="download-link" href={`${API}${artifacts[selectedFile].download_url}`}><Download size={16} /> Download {selectedFile}.csv</a>}
          </>}
        </section>

        <section className="panel" style={{ marginBottom: 20 }}>
          <div className="panel-heading"><div><h3>Stage reports</h3><p>Structured reports generated by individual pipeline stages.</p></div></div>
          {Object.keys(reports).length === 0 ? <p className="api-message">No JSON reports found for this run.</p> : Object.entries(reports).map(([name, report]) => <details key={name} style={{ padding: "12px 0", borderBottom: "1px solid #eceef4" }}><summary style={{ cursor: "pointer", fontWeight: 600 }}>{prettyLabel(name)}</summary><pre style={{ overflowX: "auto", maxHeight: 360, padding: 14, borderRadius: 10, background: "#f7f8fb", fontSize: 11, whiteSpace: "pre-wrap", overflowWrap: "anywhere" }}>{JSON.stringify(report, null, 2)}</pre></details>)}
        </section>

        <section className="panel">
          <div className="panel-heading"><div><h3>All available artifacts</h3><p>Download individual CSV, JSON and model files.</p></div></div>
          {Object.entries(artifacts).map(([name, artifact]) => <div className="report-row" key={name}><div className="report-icon"><FileSpreadsheet size={20} /></div><div><strong>{artifact.filename}</strong><small>{prettyLabel(name)}</small></div><a className="download-link" href={`${API}${artifact.download_url}`}><Download size={16} /> Download</a></div>)}
        </section>
      </>}
    </div>
  );
}

function Reports({ runId }) {
  const [reports, setReports] = useState([]);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    let cancelled = false;

    async function loadReports() {
      setLoading(true);
      setError("");

      try {
        const response = await axios.get(`${API}/reports`);

        if (!cancelled) {
          setReports(response.data.reports || []);
        }
      } catch (requestError) {
        if (!cancelled) {
          setError(
            requestError.response?.data?.detail ||
            "Could not load reports. Check the backend."
          );
        }
      } finally {
        if (!cancelled) setLoading(false);
      }
    }

    loadReports();

    return () => {
      cancelled = true;
    };
  }, [runId]);

  return (
    <div className="page-content">
      <PageTitle
        eyebrow="YOUR OUTPUTS"
        title="Reports"
        description="Access and download the reports generated by your workflow."
      />

      <section className="panel report-list">
        {loading && (
          <p className="api-message">Loading reports...</p>
        )}

        {error && <p className="api-message">{error}</p>}

        {!loading && !error && reports.length === 0 && (
          <EmptyState
            icon={FileBarChart}
            title="No reports available"
            description="Your generated reports will appear here after a workflow completes."
          />
        )}

        {reports.map(report => (
          <div className="report-row" key={report.name}>
            <div className="report-icon">
              <FileBarChart size={20} />
            </div>

            <div>
              <strong>
                {report.name.replaceAll("_", " ")}
              </strong>
              <small>{report.filename}</small>
            </div>

            <a
              href={`${API}${report.download_url}`}
              target="_blank"
              rel="noreferrer"
              className="download-link"
            >
              <Download size={16} /> Download
            </a>
          </div>
        ))}
      </section>
    </div>
  );
}

function ChatAssistant({ onClose, runId }) {
  const [sessionId, setSessionId] = useState(null);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);

  const [messages, setMessages] = useState([
    {
      role: "assistant",
      text: "Hello! I'm your AI Data Scientist. Ask me about your experiments, model performance, feature importance or reports."
    }
  ]);

  async function sendMessage(event) {
    event?.preventDefault();

    if (!input.trim() || loading) return;

    if (!runId) {
      setMessages(old => [
        ...old,
        {
          role: "assistant",
          text: "Please complete an AutoML run first. I need an active experiment to answer questions about your model."
        }
      ]);
      setInput("");
      return;
    }

    const question = input.trim();

    setMessages(old => [
      ...old,
      { role: "user", text: question }
    ]);

    setInput("");
    setLoading(true);

    try {
      const result = await axios.post(`${API}/chat`, {
        message: question,
        session_id: sessionId,
        run_id: runId
      });

      setSessionId(result.data.session_id);

      setMessages(old => [
        ...old,
        {
          role: "assistant",
          text: result.data.response
        }
      ]);
    } catch (error) {
      setMessages(old => [
        ...old,
        {
          role: "assistant",
          text:
            error.response?.data?.detail ||
            "I couldn't connect to the AI service. Please check that your FastAPI backend is running."
        }
      ]);
    } finally {
      setLoading(false);
    }
  }

  return (
    <motion.aside
      className="chat-drawer"
      initial={{ x: 430, opacity: 0 }}
      animate={{ x: 0, opacity: 1 }}
      exit={{ x: 430, opacity: 0 }}
      transition={{
        type: "spring",
        damping: 28,
        stiffness: 250
      }}
    >
      <div className="chat-head">
        <div className="chat-brand">
          <div className="chat-brand-icon">
            <Bot size={21} />
          </div>

          <div>
            <strong>AI Data Scientist</strong>
            <small><span /> Online · Gemini powered</small>
          </div>
        </div>

        <button className="top-icon" onClick={onClose}>
          <X size={19} />
        </button>
      </div>

      <div className="chat-context">
        <Sparkles size={14} />
        {runId
          ? `Grounded in experiment ${runId}`
          : "No completed experiment loaded"}
      </div>

      <div className="chat-messages">
        {messages.map((message, index) => (
          <div
            className={`chat-message ${message.role}`}
            key={index}
          >
            <div className="message-avatar">
              {message.role === "assistant"
                ? <Bot size={16} />
                : <User size={16} />}
            </div>

            <div className="message-bubble">
              {message.text}
            </div>
          </div>
        ))}

        {loading && (
          <div className="chat-message assistant">
            <div className="message-avatar">
              <Bot size={16} />
            </div>

            <div className="message-bubble typing">
              <i /><i /><i />
            </div>
          </div>
        )}
      </div>

      <form className="chat-input-area" onSubmit={sendMessage}>
        <div className="chat-input-wrap">
          <textarea
            value={input}
            onChange={event => setInput(event.target.value)}
            placeholder="Ask about your data..."
            rows={2}
            onKeyDown={event => {
              if (
                event.key === "Enter" &&
                !event.shiftKey
              ) {
                event.preventDefault();
                sendMessage();
              }
            }}
          />

          <div className="chat-input-tools">
            <span>
              <Paperclip size={15} /> Reports connected
            </span>

            <button
              type="submit"
              disabled={!input.trim() || loading}
            >
              <Send size={16} />
            </button>
          </div>
        </div>

        <small>
          AI responses are grounded in your saved project evidence.
        </small>
      </form>
    </motion.aside>
  );
}


export default function App() {
  const [active, setActive] = useState("Overview");
  const [collapsed, setCollapsed] = useState(false);
  const [chatOpen, setChatOpen] = useState(false);
  const [results, setResults] = useState(null);
  const [apiStatus, setApiStatus] = useState("checking");
  const [progress, setProgress] = useState(null);

  // Fetch the latest completed workflow results.
  async function fetchResults() {
    try {
      const response = await axios.get(`${API}/results`);
      setResults(response.data);
      setApiStatus("online");
    } catch (error) {
      if (error.response?.status === 404) {
        setApiStatus("online");
      } else {
        setApiStatus("offline");
      }
    }
  }

  // Load results when the application starts.
  useEffect(() => {
    fetchResults();

    const interval = setInterval(fetchResults, 15000);

    return () => clearInterval(interval);
  }, []);

  // Restore an active AutoML run after a browser refresh.
  // IMPORTANT: This hook must remain inside App(), before return.
  useEffect(() => {
    let cancelled = false;

    async function restoreActiveRun() {
      const savedRunId = localStorage.getItem(
        "autodatascientist_active_run_id"
      );

      if (!savedRunId) return;

      try {
        const response = await axios.get(
          `${API}/progress/${savedRunId}`
        );

        if (cancelled) return;

        const latestProgress = response.data;

        if (
          latestProgress.status === "running" ||
          latestProgress.status === "pending"
        ) {
          setProgress(latestProgress);
          setActive("Datasets");
        } else {
          localStorage.removeItem(
            "autodatascientist_active_run_id"
          );

          if (latestProgress.status === "completed") {
            await fetchResults();
          }

          if (latestProgress.status === "failed") {
            setProgress(latestProgress);
            setActive("Datasets");
          }
        }
      } catch (error) {
        if (cancelled) return;

        if (error.response?.status === 404) {
          localStorage.removeItem(
            "autodatascientist_active_run_id"
          );
        } else {
          console.error(
            "Could not restore AutoML progress:",
            error
          );
        }
      }
    }

    restoreActiveRun();

    return () => {
      cancelled = true;
    };
  }, []);

  // Poll the active run, even when navigating between pages.
  useEffect(() => {
    if (!progress?.run_id) return;

    if (
      progress.status === "completed" ||
      progress.status === "failed"
    ) {
      return;
    }

    let cancelled = false;

    const interval = setInterval(async () => {
      try {
        const response = await axios.get(
          `${API}/progress/${progress.run_id}`
        );

        if (cancelled) return;

        const latestProgress = response.data;

        setProgress(latestProgress);

        if (latestProgress.status === "completed") {
          localStorage.removeItem(
            "autodatascientist_active_run_id"
          );

          clearInterval(interval);

          await fetchResults();

          if (!cancelled && active === "Datasets") {
            setActive("Experiments");
          }
        }

        if (latestProgress.status === "failed") {
          localStorage.removeItem(
            "autodatascientist_active_run_id"
          );

          clearInterval(interval);

          console.error(
            "AutoML workflow failed:",
            latestProgress.error
          );
        }
      } catch (error) {
        console.error(
          "Global progress polling error:",
          error
        );
      }
    }, 2000);

    return () => {
      cancelled = true;
      clearInterval(interval);
    };
  }, [progress?.run_id, progress?.status, active]);

  function navigate(label) {
    if (label === "AI Assistant") {
      setChatOpen(true);
    } else {
      setActive(label);
    }
  }

  const isClassification = String(
    results?.problem_type ?? ""
  ).toLowerCase().includes("classification");

  const evaluationMetrics =
    results?.evaluation_report?.metrics ?? {};

  const dynamicMetrics = results
    ? [
        ...(isClassification
          ? [
              {
                label: "Test Accuracy",
                value:
                  evaluationMetrics.accuracy != null
                    ? `${(
                        evaluationMetrics.accuracy * 100
                      ).toFixed(2)}%`
                    : "—",
                detail: "Overall correct predictions",
                icon: Gauge,
                color: "violet"
              },
              {
                label: "Precision (Macro)",
                value:
                  evaluationMetrics.precision_macro?.toFixed(4) ??
                  "—",
                detail: "Macro-averaged precision",
                icon: Target,
                color: "blue"
              },
              {
                label: "Recall (Macro)",
                value:
                  evaluationMetrics.recall_macro?.toFixed(4) ??
                  "—",
                detail: "Macro-averaged recall",
                icon: Activity,
                color: "mint"
              },
              {
                label: "F1 Score (Macro)",
                value:
                  evaluationMetrics.f1_macro?.toFixed(4) ??
                  "—",
                detail: "Balance of precision and recall",
                icon: TrendingUp,
                color: "peach"
              }
            ]
          : [
              {
                label: "Test R² Score",
                value:
                  evaluationMetrics.r2?.toFixed(4) ?? "—",
                detail: "Model explanatory power",
                icon: Gauge,
                color: "violet"
              },
              {
                label: "Test RMSE",
                value:
                  evaluationMetrics.rmse?.toFixed(4) ?? "—",
                detail: "Root mean squared error",
                icon: Target,
                color: "blue"
              },
              {
                label: "Test MAE",
                value:
                  evaluationMetrics.mae?.toFixed(4) ?? "—",
                detail: "Mean absolute error",
                icon: Activity,
                color: "mint"
              }
            ]),
        {
          label: "Best Model",
          value:
            results.best_experiment?.best_model ?? "—",
          detail:
            results.problem_type ?? "Model not available",
          icon: BrainCircuit,
          color: "peach"
        }
      ]
    : [];

  const optimizationMetric =
    results?.best_experiment?.metric ??
    results?.best_experiment?.optimization_metric ??
    results?.optimization_metric ??
    (isClassification ? "f1_macro" : "rmse");

  const bestRound = results?.best_experiment?.round;

  const dynamicExperiments =
    results?.experiment_history
      ?.map(item => ({
        model: `${item.round?.replace(
          "round_",
          "Round "
        )} · ${item.best_model}`,
        score: Number(item.cv_score),
        isBest: item.round === bestRound
      }))
      .filter(item => Number.isFinite(item.score)) ?? [];

  const dynamicFeatures =
    results?.shap_report?.top_features
      ?.map(item => ({
        name: item.feature
          .replace(/^numerical__/, "")
          .replace(/^categorical__/, "")
          .replaceAll("_", " "),
        value: Number(item.mean_absolute_shap)
      }))
      .filter(item => Number.isFinite(item.value)) ?? [];

  const shapExplainer =
    results?.shap_report?.explainer ??
    results?.shap_report?.explainer_type ??
    "SHAP";

  const page = {
    Overview: (
      <Dashboard
        setActive={navigate}
        onChat={() => setChatOpen(true)}
        metricsData={dynamicMetrics}
        experimentsData={dynamicExperiments}
        featuresData={dynamicFeatures}
        runId={results?.run_id}
        optimizationMetric={optimizationMetric}
      />
    ),

    Experiments: (
      <Experiments
        metricsData={dynamicMetrics}
        experimentsData={dynamicExperiments}
        runId={results?.run_id}
        optimizationMetric={optimizationMetric}
      />
    ),

    Explainability: (
      <Explainability
        featuresData={dynamicFeatures}
        explainer={shapExplainer}
      />
    ),

    Datasets: (
      <Datasets
        setActive={navigate}
        progress={progress}
        setProgress={setProgress}
      />
    ),

    "Stage Inspector": (
      <StageInspector runId={results?.run_id} />
    ),

    Reports: (
      <Reports runId={results?.run_id} />
    ),

    "AI Assistant": (
      <Dashboard
        setActive={navigate}
        onChat={() => setChatOpen(true)}
        metricsData={dynamicMetrics}
        experimentsData={dynamicExperiments}
        featuresData={dynamicFeatures}
        runId={results?.run_id}
        optimizationMetric={optimizationMetric}
      />
    )
  }[active];

  return (
    <div className="app-shell">
      <Sidebar
        active={active}
        setActive={navigate}
        collapsed={collapsed}
        setCollapsed={setCollapsed}
      />

      <main className="main-area">
        <Topbar active={active} />

        <div className="api-status-indicator">
          <span className={`api-dot ${apiStatus}`} />
          API {apiStatus}
          {results && (
            <span> · Run {results.run_id}</span>
          )}
        </div>

        <AnimatePresence mode="wait">
          <motion.div
            key={active}
            initial={{ opacity: 0, y: 8 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -5 }}
            transition={{ duration: 0.2 }}
          >
            {page}
          </motion.div>
        </AnimatePresence>
      </main>

      <AnimatePresence>
        {chatOpen && (
          <>
            <div
              className="chat-backdrop"
              onClick={() => setChatOpen(false)}
            />

            <ChatAssistant
              onClose={() => setChatOpen(false)}
              runId={results?.run_id}
            />
          </>
        )}
      </AnimatePresence>

      <button
        className="floating-ai"
        onClick={() => setChatOpen(true)}
      >
        <Sparkles size={18} />
        <span>Ask AI</span>
      </button>
    </div>
  );
}
