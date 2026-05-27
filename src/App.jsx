import React, { useState, useEffect, useRef } from 'react';

export default function App() {
  // Navigation State: 'chat' | 'training' | 'dataset'
  const [activeTab, setActiveTab] = useState('chat');
  
  // Model Training Status States
  const [modelTrained, setModelTrained] = useState(false);
  const [trainingStatus, setTrainingStatus] = useState('idle'); // 'idle' | 'starting' | 'training' | 'completed' | 'failed'
  const [progressInfo, setProgressInfo] = useState({
    epoch: 0,
    step: 0,
    loss: 0,
    total_steps: 0,
    error: null
  });
  const [lossHistory, setLossHistory] = useState([]);
  const [trainingLogs, setTrainingLogs] = useState([]);
  
  // Training Form Configurations
  const [epochs, setEpochs] = useState(5);
  const [learningRate, setLearningRate] = useState(5e-5);
  const [batchSize, setBatchSize] = useState(2);
  const [baseModel, setBaseModel] = useState('distilgpt2');
  
  // Dataset Management States
  const [dataset, setDataset] = useState([]);
  const [searchQuery, setSearchQuery] = useState('');
  const [newQuestion, setNewQuestion] = useState('');
  const [newAnswer, setNewAnswer] = useState('');
  const [isAddingPair, setIsAddingPair] = useState(false);
  
  // Chat States
  const [chatMessages, setChatMessages] = useState([
    {
      sender: 'bot',
      text: 'Welcome to the RBU / RCOEM AI Chatbot Assistant! Ask me any questions about admissions, placements, departments, or campus life at Ramdeobaba University.',
      timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })
    }
  ]);
  const [userInput, setUserInput] = useState('');
  const [isTyping, setIsTyping] = useState(false);
  
  // Ref for auto-scrolling chat
  const chatEndRef = useRef(null);

  // Poll intervals
  const statusPollRef = useRef(null);

  // Load dataset and initial model status on mount
  useEffect(() => {
    fetchDataset();
    fetchTrainingStatus();
    
    // Start interval to poll training status (every 3 seconds)
    statusPollRef.current = setInterval(() => {
      fetchTrainingStatus();
    }, 3000);

    return () => {
      if (statusPollRef.current) clearInterval(statusPollRef.current);
    };
  }, []);

  // Auto-scroll to bottom of chat
  useEffect(() => {
    chatEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [chatMessages, isTyping]);

  // Handle building loss history when training progress updates
  useEffect(() => {
    if (progressInfo.loss > 0 && progressInfo.step > 0) {
      setLossHistory(prev => {
        // Prevent adding duplicate steps
        if (prev.length > 0 && prev[prev.length - 1].step === progressInfo.step) {
          return prev;
        }
        const updated = [...prev, { step: progressInfo.step, loss: progressInfo.loss }];
        return updated;
      });
      
      const timestamp = new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' });
      const logMessage = `[${timestamp}] Epoch ${progressInfo.epoch} | Step ${progressInfo.step}/${progressInfo.total_steps} | Loss: ${progressInfo.loss}`;
      setTrainingLogs(prev => {
        if (prev.includes(logMessage)) return prev;
        return [...prev, logMessage];
      });
    }
  }, [progressInfo.step, progressInfo.loss, progressInfo.epoch]);

  // API Call: Fetch Training Status
  const fetchTrainingStatus = async () => {
    try {
      const res = await fetch('/api/train/status');
      if (res.ok) {
        const data = await res.json();
        setTrainingStatus(data.status);
        setModelTrained(data.model_trained);
        
        if (data.status === 'training' || data.status === 'starting' || data.status === 'completed' || data.status === 'failed') {
          setProgressInfo({
            epoch: data.epoch || 0,
            step: data.step || 0,
            loss: data.loss || 0,
            total_steps: data.total_steps || 0,
            error: data.error || null
          });
        }
        
        if (data.status === 'completed') {
          setModelTrained(true);
        }
      }
    } catch (err) {
      console.error('Error fetching training status:', err);
    }
  };

  // API Call: Fetch Dataset
  const fetchDataset = async () => {
    try {
      const res = await fetch('/api/dataset');
      if (res.ok) {
        const data = await res.json();
        setDataset(data);
      }
    } catch (err) {
      console.error('Error fetching dataset:', err);
    }
  };

  // API Call: Start Fine-Tuning
  const startFineTuning = async () => {
    setLossHistory([]);
    setTrainingLogs([`[${new Date().toLocaleTimeString()}] Triggering fine-tuning job on backend...`]);
    
    try {
      const res = await fetch('/api/train', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          epochs: parseInt(epochs),
          learning_rate: parseFloat(learningRate),
          batch_size: parseInt(batchSize),
          model_name: baseModel
        })
      });
      
      if (res.ok) {
        const data = await res.json();
        setTrainingStatus('starting');
        setTrainingLogs(prev => [...prev, `[${new Date().toLocaleTimeString()}] Subprocess started. Model preparation underway...`]);
      } else {
        const errData = await res.json();
        setTrainingLogs(prev => [...prev, `[ERROR] Failed to start training: ${errData.detail || 'Unknown error'}`]);
      }
    } catch (err) {
      setTrainingLogs(prev => [...prev, `[ERROR] Network error during request: ${err.message}`]);
    }
  };

  // API Call: Add Q&A Pair
  const addQAPair = async (e) => {
    e.preventDefault();
    if (!newQuestion.trim() || !newAnswer.trim()) return;

    try {
      const res = await fetch('/api/dataset/add', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          instruction: newQuestion,
          response: newAnswer
        })
      });
      
      if (res.ok) {
        setNewQuestion('');
        setNewAnswer('');
        setIsAddingPair(false);
        fetchDataset();
      }
    } catch (err) {
      console.error('Error adding Q&A pair:', err);
    }
  };

  // API Call: Delete Q&A Pair
  const deleteQAPair = async (index) => {
    if (!confirm('Are you sure you want to delete this Q&A pair?')) return;
    try {
      const res = await fetch(`/api/dataset/${index}`, {
        method: 'DELETE'
      });
      if (res.ok) {
        fetchDataset();
      }
    } catch (err) {
      console.error('Error deleting Q&A pair:', err);
    }
  };

  // API Call: Send Chat Message
  const sendChatMessage = async (textToSend) => {
    const text = textToSend || userInput;
    if (!text.trim()) return;

    if (!textToSend) {
      setUserInput('');
    }

    const timestamp = new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
    setChatMessages(prev => [...prev, { sender: 'user', text, timestamp }]);
    setIsTyping(true);

    try {
      const res = await fetch('/api/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ message: text })
      });
      
      if (res.ok) {
        const data = await res.json();
        setIsTyping(false);
        setChatMessages(prev => [...prev, {
          sender: 'bot',
          text: data.response,
          timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
          isTrained: data.is_trained
        }]);
      } else {
        setIsTyping(false);
        setChatMessages(prev => [...prev, {
          sender: 'bot',
          text: 'Sorry, I encountered an error communicating with the model backend.',
          timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })
        }]);
      }
    } catch (err) {
      setIsTyping(false);
      setChatMessages(prev => [...prev, {
        sender: 'bot',
        text: 'Network error. Please make sure the FastAPI server is running.',
        timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })
      }]);
    }
  };

  // Render SVG Causal Loss Graph
  const renderLossGraph = () => {
    if (lossHistory.length < 2) {
      return (
        <div style={{
          height: '150px',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'center',
          border: '1px dashed var(--border-light)',
          borderRadius: '8px',
          color: 'var(--text-secondary)',
          fontSize: '0.85rem'
        }}>
          Waiting for loss metrics (at least 2 points required)...
        </div>
      );
    }

    const width = 600;
    const height = 150;
    const padding = 25;
    
    const losses = lossHistory.map(h => h.loss);
    const steps = lossHistory.map(h => h.step);
    
    const maxLoss = Math.max(...losses, 1e-4);
    const minLoss = Math.min(...losses, 0);
    const lossRange = maxLoss - minLoss || 1.0;
    
    const minStep = Math.min(...steps);
    const maxStep = Math.max(...steps);
    const stepRange = maxStep - minStep || 1.0;

    const points = lossHistory.map((item) => {
      const x = padding + ((item.step - minStep) / stepRange) * (width - 2 * padding);
      const y = height - padding - ((item.loss - minLoss) / lossRange) * (height - 2 * padding);
      return `${x},${y}`;
    }).join(' ');

    return (
      <div style={{ background: 'rgba(0,0,0,0.2)', padding: '12px', borderRadius: '8px', border: '1px solid var(--border-light)' }}>
        <svg viewBox={`0 0 ${width} ${height}`} width="100%" height={height} style={{ overflow: 'visible' }}>
          {/* Grid lines */}
          <line x1={padding} y1={padding} x2={width-padding} y2={padding} stroke="rgba(255,255,255,0.05)" />
          <line x1={padding} y1={height-padding} x2={width-padding} y2={height-padding} stroke="rgba(255,255,255,0.1)" />
          
          {/* Sparkline Polyline */}
          <polyline
            fill="none"
            stroke="url(#gradient-indigo-cyan)"
            strokeWidth="3"
            strokeLinecap="round"
            strokeLinejoin="round"
            points={points}
          />
          
          {/* Data Points */}
          {lossHistory.map((item, idx) => {
            const x = padding + ((item.step - minStep) / stepRange) * (width - 2 * padding);
            const y = height - padding - ((item.loss - minLoss) / lossRange) * (height - 2 * padding);
            return (
              <g key={idx}>
                <circle cx={x} cy={y} r="4" fill="var(--secondary)" />
                <title>Step: {item.step}, Loss: {item.loss}</title>
              </g>
            );
          })}

          {/* Labels */}
          <text x={padding} y={height - 5} fill="var(--text-muted)" fontSize="10">{minStep} step</text>
          <text x={width - padding - 40} y={height - 5} fill="var(--text-muted)" fontSize="10">{maxStep} step</text>
          
          <text x={5} y={padding + 5} fill="var(--text-muted)" fontSize="10">{maxLoss.toFixed(2)}</text>
          <text x={5} y={height - padding} fill="var(--text-muted)" fontSize="10">{minLoss.toFixed(2)}</text>
          
          <defs>
            <linearGradient id="gradient-indigo-cyan" x1="0" y1="0" x2="1" y2="0">
              <stop offset="0%" stopColor="var(--primary)" />
              <stop offset="100%" stopColor="var(--secondary)" />
            </linearGradient>
          </defs>
        </svg>
      </div>
    );
  };

  // Filter dataset based on search
  const filteredDataset = dataset.filter(item => 
    item.instruction.toLowerCase().includes(searchQuery.toLowerCase()) || 
    item.response.toLowerCase().includes(searchQuery.toLowerCase())
  );

  return (
    <div className="app-container">
      {/* SIDEBAR PANEL */}
      <aside style={styles.sidebar}>
        <div>
          <div style={styles.sidebarHeader}>
            <span style={styles.logoIcon}>🤖</span>
            <div>
              <h2 style={styles.titleText}>RBU ChatBot</h2>
              <p style={styles.subtitleText}>Fine-Tuning System</p>
            </div>
          </div>

          {/* Model Status Indicator */}
          <div style={styles.statusBox}>
            <div style={styles.statusBoxLabel}>Neural Net Status</div>
            <div style={styles.statusBoxIndicator}>
              {trainingStatus === 'training' || trainingStatus === 'starting' ? (
                <>
                  <span className="animate-spin" style={{...styles.dot, backgroundColor: 'var(--secondary)', display: 'inline-block', width: '10px', height: '10px', borderRadius: '50%'}}></span>
                  <span style={{ color: 'var(--secondary)', fontWeight: 600, fontSize: '0.9rem' }}>Training Model...</span>
                </>
              ) : modelTrained ? (
                <>
                  <span style={{...styles.dot, backgroundColor: 'var(--success)', filter: 'drop-shadow(0 0 4px var(--success))'}}></span>
                  <span style={{ color: 'var(--success)', fontWeight: 600, fontSize: '0.9rem' }}>Model Fine-Tuned</span>
                </>
              ) : (
                <>
                  <span style={{...styles.dot, backgroundColor: 'var(--warning)', filter: 'drop-shadow(0 0 4px var(--warning))'}}></span>
                  <span style={{ color: 'var(--warning)', fontWeight: 600, fontSize: '0.9rem' }}>Untrained (Base Model)</span>
                </>
              )}
            </div>
          </div>

          {/* Navigation Links */}
          <nav style={styles.navMenu}>
            <button 
              onClick={() => setActiveTab('chat')} 
              style={{...styles.navBtn, ...(activeTab === 'chat' ? styles.navBtnActive : {})}}
            >
              <span style={{fontSize: '1.1rem'}}>💬</span> Interactive Chatbot
            </button>
            <button 
              onClick={() => setActiveTab('training')} 
              style={{...styles.navBtn, ...(activeTab === 'training' ? styles.navBtnActive : {})}}
            >
              <span style={{fontSize: '1.1rem'}}>⚙️</span> Model & Training
            </button>
            <button 
              onClick={() => setActiveTab('dataset')} 
              style={{...styles.navBtn, ...(activeTab === 'dataset' ? styles.navBtnActive : {})}}
            >
              <span style={{fontSize: '1.1rem'}}>📂</span> Dataset Manager ({dataset.length})
            </button>
          </nav>
        </div>

        {/* Footer */}
        <div style={styles.sidebarFooter}>
          <div style={{fontSize: '0.75rem', color: 'var(--text-muted)'}}>
            Shri Ramdeobaba College of Engineering and Management
          </div>
        </div>
      </aside>

      {/* MAIN VIEWPORT */}
      <main style={styles.mainContent}>
        
        {/* INTERACTIVE CHAT PANEL */}
        {activeTab === 'chat' && (
          <section className="animate-fade-in" style={styles.panelSection}>
            <div style={styles.panelHeader}>
              <div>
                <h1 style={styles.panelTitle}>AI Chat Assistant</h1>
                <p style={styles.panelSubtitle}>Query the RBU knowledge base using the fine-tuned LLM</p>
              </div>
              <button 
                onClick={() => setChatMessages([{
                  sender: 'bot',
                  text: 'Chat history cleared. What can I help you with regarding RBU / RCOEM?',
                  timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })
                }])} 
                className="btn btn-secondary"
                style={{padding: '6px 12px', fontSize: '0.8rem'}}
              >
                Clear Chat
              </button>
            </div>

            {/* Chat Messages Log */}
            <div className="glass-panel" style={styles.chatLog}>
              {chatMessages.map((msg, idx) => (
                <div 
                  key={idx} 
                  style={{
                    ...styles.chatBubbleContainer,
                    justifyContent: msg.sender === 'user' ? 'flex-end' : 'flex-start'
                  }}
                >
                  {msg.sender === 'bot' && (
                    <div style={{...styles.chatAvatar, background: 'linear-gradient(135deg, var(--primary) 0%, var(--secondary) 100%)'}}>
                      🤖
                    </div>
                  )}
                  
                  <div style={{
                    ...styles.chatBubble,
                    backgroundColor: msg.sender === 'user' ? 'var(--primary)' : 'rgba(255, 255, 255, 0.05)',
                    border: msg.sender === 'user' ? 'none' : '1px solid var(--border-light)',
                    borderTopRightRadius: msg.sender === 'user' ? '2px' : '12px',
                    borderTopLeftRadius: msg.sender === 'user' ? '12px' : '2px',
                  }}>
                    <div style={{fontSize: '0.95rem'}}>{msg.text}</div>
                    
                    <div style={{
                      display: 'flex', 
                      justifyContent: 'space-between', 
                      alignItems: 'center', 
                      marginTop: '6px', 
                      fontSize: '0.7rem', 
                      color: msg.sender === 'user' ? 'rgba(255,255,255,0.7)' : 'var(--text-muted)'
                    }}>
                      <span>{msg.timestamp}</span>
                      {msg.sender === 'bot' && (
                        <span style={{ 
                          fontSize: '0.65rem', 
                          background: msg.isTrained ? 'rgba(16, 185, 129, 0.15)' : 'rgba(245, 158, 11, 0.15)',
                          color: msg.isTrained ? 'var(--success)' : 'var(--warning)',
                          padding: '1px 5px',
                          borderRadius: '4px',
                          marginLeft: '10px'
                        }}>
                          {msg.isTrained ? 'LLM Fine-Tuned' : 'Offline Mode'}
                        </span>
                      )}
                    </div>
                  </div>

                  {msg.sender === 'user' && (
                    <div style={{...styles.chatAvatar, background: 'rgba(255, 255, 255, 0.15)'}}>
                      👤
                    </div>
                  )}
                </div>
              ))}

              {isTyping && (
                <div style={styles.chatBubbleContainer}>
                  <div style={{...styles.chatAvatar, background: 'linear-gradient(135deg, var(--primary) 0%, var(--secondary) 100%)'}}>
                    🤖
                  </div>
                  <div style={{
                    ...styles.chatBubble,
                    backgroundColor: 'rgba(255, 255, 255, 0.03)',
                    border: '1px solid var(--border-light)',
                    borderTopLeftRadius: '2px',
                    width: '70px',
                    display: 'flex',
                    justifyContent: 'center',
                    gap: '4px',
                    padding: '12px'
                  }}>
                    <span className="dot-typing" style={styles.typingDot}></span>
                    <span className="dot-typing" style={{...styles.typingDot, animationDelay: '0.2s'}}></span>
                    <span className="dot-typing" style={{...styles.typingDot, animationDelay: '0.4s'}}></span>
                  </div>
                </div>
              )}
              
              <div ref={chatEndRef} />
            </div>

            {/* Quick Prompts */}
            <div style={styles.quickPrompts}>
              <span style={{fontSize: '0.8rem', color: 'var(--text-muted)', display: 'inline-flex', alignItems: 'center'}}>Suggestions:</span>
              <button onClick={() => sendChatMessage("What is RCOEM?")} style={styles.promptChip}>
                What is RCOEM?
              </button>
              <button onClick={() => sendChatMessage("How can I get admission to Ramdeobaba University?")} style={styles.promptChip}>
                Admission Process
              </button>
              <button onClick={() => sendChatMessage("Tell me about RCOEM placements.")} style={styles.promptChip}>
                Placement Info
              </button>
              <button onClick={() => sendChatMessage("What is the average placement package?")} style={styles.promptChip}>
                Average Package
              </button>
            </div>

            {/* Input Bar */}
            <div style={styles.chatInputContainer}>
              <input 
                type="text" 
                value={userInput}
                onChange={(e) => setUserInput(e.target.value)}
                onKeyDown={(e) => { if (e.key === 'Enter') sendChatMessage(); }}
                placeholder="Ask something about RCOEM/RBU (e.g. placements, departments, fees)..." 
                className="glass-input"
                style={{ flex: 1, height: '48px', borderRadius: '12px' }}
                disabled={isTyping}
              />
              <button 
                onClick={() => sendChatMessage()} 
                className="btn btn-primary"
                style={{ width: '48px', height: '48px', padding: 0, borderRadius: '12px' }}
                disabled={!userInput.trim() || isTyping}
              >
                ➔
              </button>
            </div>
          </section>
        )}

        {/* MODEL & TRAINING PANEL */}
        {activeTab === 'training' && (
          <section className="animate-fade-in" style={styles.panelSection}>
            <div style={styles.panelHeader}>
              <div>
                <h1 style={styles.panelTitle}>Model Tuning Studio</h1>
                <p style={styles.panelSubtitle}>Configure hyperparameters and trigger local fine-tuning via PyTorch</p>
              </div>
            </div>

            <div style={styles.gridTwoColumns}>
              
              {/* Training config form */}
              <div className="glass-panel" style={styles.panelCard}>
                <h3 style={styles.cardTitle}>Tuning Hyperparameters</h3>
                
                <div style={styles.formGroup}>
                  <label style={styles.formLabel}>Base Pretrained Model</label>
                  <select 
                    value={baseModel} 
                    onChange={(e) => setBaseModel(e.target.value)} 
                    className="glass-input"
                    style={{width: '100%'}}
                    disabled={trainingStatus === 'training' || trainingStatus === 'starting'}
                  >
                    <option value="distilgpt2">distilgpt2 (350MB, Recommended Causal Model)</option>
                    <option value="gpt2">gpt2 (500MB)</option>
                  </select>
                  <small style={{color: 'var(--text-muted)', fontSize: '0.75rem', marginTop: '4px', display: 'block'}}>
                    DistilGPT2 has 82M parameters and provides fast fine-tuning on standard CPU systems.
                  </small>
                </div>

                <div style={styles.formGroup}>
                  <label style={styles.formLabel}>Training Epochs ({epochs})</label>
                  <input 
                    type="range" 
                    min="1" 
                    max="15" 
                    value={epochs}
                    onChange={(e) => setEpochs(e.target.value)}
                    style={{width: '100%', accentColor: 'var(--primary)'}}
                    disabled={trainingStatus === 'training' || trainingStatus === 'starting'}
                  />
                  <div style={{display: 'flex', justifyContent: 'space-between', fontSize: '0.75rem', color: 'var(--text-muted)'}}>
                    <span>1 epoch</span>
                    <span>15 epochs</span>
                  </div>
                </div>

                <div style={styles.gridTwoColumns}>
                  <div style={styles.formGroup}>
                    <label style={styles.formLabel}>Learning Rate</label>
                    <select 
                      value={learningRate} 
                      onChange={(e) => setLearningRate(e.target.value)} 
                      className="glass-input"
                      style={{width: '100%'}}
                      disabled={trainingStatus === 'training' || trainingStatus === 'starting'}
                    >
                      <option value={1e-5}>1e-5 (Slow)</option>
                      <option value={3e-5}>3e-5 (Moderate)</option>
                      <option value={5e-5}>5e-5 (Standard)</option>
                      <option value={1e-4}>1e-4 (Aggressive)</option>
                    </select>
                  </div>

                  <div style={styles.formGroup}>
                    <label style={styles.formLabel}>Batch Size</label>
                    <select 
                      value={batchSize} 
                      onChange={(e) => setBatchSize(e.target.value)} 
                      className="glass-input"
                      style={{width: '100%'}}
                      disabled={trainingStatus === 'training' || trainingStatus === 'starting'}
                    >
                      <option value={1}>1 (Lowest RAM)</option>
                      <option value={2}>2 (Standard)</option>
                      <option value={4}>4 (High RAM)</option>
                    </select>
                  </div>
                </div>

                <button 
                  onClick={startFineTuning} 
                  className="btn btn-primary"
                  style={{width: '100%', marginTop: '10px', height: '45px'}}
                  disabled={trainingStatus === 'training' || trainingStatus === 'starting' || dataset.length === 0}
                >
                  {trainingStatus === 'training' || trainingStatus === 'starting' ? (
                    <>
                      <span className="animate-spin">⏳</span> Running Fine-Tuning...
                    </>
                  ) : (
                    '🚀 Start Causal Fine-Tuning'
                  )}
                </button>
                {dataset.length === 0 && (
                  <p style={{color: 'var(--error)', fontSize: '0.75rem', marginTop: '6px', textAlign: 'center'}}>
                    Cannot train! The training dataset is empty.
                  </p>
                )}
              </div>

              {/* Progress & Loss Graph */}
              <div className="glass-panel" style={styles.panelCard}>
                <h3 style={styles.cardTitle}>Live Optimization Tracker</h3>
                
                {/* Progress bar */}
                {(trainingStatus === 'training' || trainingStatus === 'starting' || trainingStatus === 'completed') && (
                  <div style={{marginBottom: '20px'}}>
                    <div style={{display: 'flex', justifyContent: 'space-between', fontSize: '0.85rem', marginBottom: '6px'}}>
                      <span>Training Steps Progress</span>
                      <span>
                        {progressInfo.total_steps > 0 
                          ? `${progressInfo.step} / ${progressInfo.total_steps} steps`
                          : 'Preparing...'}
                      </span>
                    </div>
                    <div style={styles.progressBarBg}>
                      <div style={{
                        ...styles.progressBarFill, 
                        width: progressInfo.total_steps > 0 
                          ? `${(progressInfo.step / progressInfo.total_steps) * 100}%` 
                          : '5%'
                      }} />
                    </div>
                    <div style={{display: 'flex', justifyContent: 'space-between', fontSize: '0.75rem', color: 'var(--text-secondary)', marginTop: '4px'}}>
                      <span>Epoch: {progressInfo.epoch} / {epochs}</span>
                      <span>Current Loss: {progressInfo.loss > 0 ? progressInfo.loss.toFixed(4) : 'N/A'}</span>
                    </div>
                  </div>
                )}

                {/* SVG Loss Graph */}
                {renderLossGraph()}
                
                {progressInfo.error && (
                  <div style={{marginTop: '10px', padding: '10px', background: 'rgba(239, 68, 68, 0.15)', border: '1px solid rgba(239, 68, 68, 0.3)', borderRadius: '6px', color: '#fca5a5', fontSize: '0.8rem'}}>
                    <strong>Training Error:</strong> {progressInfo.error}
                  </div>
                )}
              </div>

            </div>

            {/* Training Logs terminal */}
            <div className="glass-panel" style={{...styles.panelCard, marginTop: '20px'}}>
              <h3 style={styles.cardTitle}>Subprocess Console Stream</h3>
              <div style={styles.consoleLog}>
                {trainingLogs.length === 0 ? (
                  <div style={{color: 'var(--text-muted)'}}>[Console idle] Click Start Causal Fine-Tuning to stream console logs...</div>
                ) : (
                  trainingLogs.map((log, idx) => (
                    <div key={idx} style={{fontFamily: 'monospace', fontSize: '0.8rem', paddingBottom: '4px'}}>{log}</div>
                  ))
                )}
                {trainingStatus === 'training' && (
                  <div style={{color: 'var(--secondary)', fontSize: '0.8rem', fontFamily: 'monospace'}}>● Subprocess running, polling log stream...</div>
                )}
                {trainingStatus === 'completed' && (
                  <div style={{color: 'var(--success)', fontSize: '0.8rem', fontFamily: 'monospace'}}>[COMPLETED] Causal weights generated and loaded! Try chat.</div>
                )}
              </div>
            </div>

          </section>
        )}

        {/* DATASET MANAGER PANEL */}
        {activeTab === 'dataset' && (
          <section className="animate-fade-in" style={styles.panelSection}>
            <div style={styles.panelHeader}>
              <div>
                <h1 style={styles.panelTitle}>Knowledge Dataset Base</h1>
                <p style={styles.panelSubtitle}>View, search, or add structured facts used for training the model</p>
              </div>
              <button 
                onClick={() => setIsAddingPair(!isAddingPair)} 
                className="btn btn-primary"
                style={{padding: '8px 16px'}}
              >
                {isAddingPair ? '✕ Cancel' : '➕ Add Q&A Pair'}
              </button>
            </div>

            {/* Add Q&A Form */}
            {isAddingPair && (
              <form onSubmit={addQAPair} className="glass-panel animate-fade-in" style={{...styles.panelCard, marginBottom: '20px'}}>
                <h3 style={styles.cardTitle}>New Custom Fact Entry</h3>
                <div style={styles.formGroup}>
                  <label style={styles.formLabel}>User Prompt / Question</label>
                  <input 
                    type="text" 
                    value={newQuestion}
                    onChange={(e) => setNewQuestion(e.target.value)}
                    placeholder="e.g. What is the fee structure for MBA?" 
                    className="glass-input"
                    style={{width: '100%'}}
                    required
                  />
                </div>
                <div style={styles.formGroup}>
                  <label style={styles.formLabel}>Model Response / Answer</label>
                  <textarea 
                    value={newAnswer}
                    onChange={(e) => setNewAnswer(e.target.value)}
                    placeholder="e.g. The MBA fee structure is approximately INR 1.15 Lakhs per year, subject to regulatory authority rules. Apply on rbunagpur.in." 
                    className="glass-input"
                    style={{width: '100%', height: '80px', resize: 'vertical'}}
                    required
                  />
                </div>
                <button type="submit" className="btn btn-accent" style={{height: '38px'}}>
                  Save Entry
                </button>
              </form>
            )}

            {/* Search and table */}
            <div className="glass-panel" style={styles.panelCard}>
              <div style={{display: 'flex', alignItems: 'center', gap: '10px', marginBottom: '16px'}}>
                <span style={{fontSize: '1.2rem', color: 'var(--text-secondary)'}}>🔍</span>
                <input 
                  type="text" 
                  value={searchQuery}
                  onChange={(e) => setSearchQuery(e.target.value)}
                  placeholder="Filter dataset by keyword..." 
                  className="glass-input"
                  style={{flex: 1, padding: '8px 12px'}}
                />
              </div>

              <div style={styles.tableResponsive}>
                <table style={styles.datasetTable}>
                  <thead>
                    <tr style={styles.tableHeaderRow}>
                      <th style={styles.tableHeaderCell}>#</th>
                      <th style={styles.tableHeaderCell}>User Question</th>
                      <th style={styles.tableHeaderCell}>Target Answer</th>
                      <th style={styles.tableHeaderCell}>Actions</th>
                    </tr>
                  </thead>
                  <tbody>
                    {filteredDataset.length === 0 ? (
                      <tr>
                        <td colSpan="4" style={{textAlign: 'center', padding: '24px', color: 'var(--text-secondary)'}}>
                          No dataset items found matching "{searchQuery}"
                        </td>
                      </tr>
                    ) : (
                      filteredDataset.map((item, idx) => (
                        <tr key={idx} style={styles.tableBodyRow}>
                          <td style={{...styles.tableBodyCell, color: 'var(--text-muted)'}}>{idx + 1}</td>
                          <td style={{...styles.tableBodyCell, fontWeight: 500}}>{item.instruction}</td>
                          <td style={{...styles.tableBodyCell, color: 'var(--text-secondary)'}}>{item.response}</td>
                          <td style={styles.tableBodyCell}>
                            <button 
                              onClick={() => deleteQAPair(idx)} 
                              className="btn btn-danger"
                              style={{padding: '4px 8px', fontSize: '0.75rem', borderRadius: '4px'}}
                            >
                              Delete
                            </button>
                          </td>
                        </tr>
                      ))
                    )}
                  </tbody>
                </table>
              </div>
            </div>
          </section>
        )}

      </main>
    </div>
  );
}

// Inline Styles to avoid CSS load issues for component structure
const styles = {
  sidebar: {
    width: '280px',
    backgroundColor: '#0a0e1a',
    borderRight: '1px solid var(--border-light)',
    padding: '24px',
    display: 'flex',
    flexDirection: 'column',
    justifyContent: 'space-between',
    flexShrink: 0
  },
  sidebarHeader: {
    display: 'flex',
    alignItems: 'center',
    gap: '12px',
    marginBottom: '30px'
  },
  logoIcon: {
    fontSize: '2.2rem',
    filter: 'drop-shadow(0 0 8px var(--primary))'
  },
  titleText: {
    fontSize: '1.2rem',
    fontWeight: 800,
    color: '#fff',
    lineHeight: 1.2
  },
  subtitleText: {
    fontSize: '0.75rem',
    color: 'var(--text-secondary)',
    letterSpacing: '0.05em',
    textTransform: 'uppercase'
  },
  statusBox: {
    backgroundColor: 'rgba(255,255,255,0.03)',
    border: '1px solid var(--border-light)',
    borderRadius: '10px',
    padding: '12px',
    marginBottom: '30px'
  },
  statusBoxLabel: {
    fontSize: '0.7rem',
    color: 'var(--text-muted)',
    textTransform: 'uppercase',
    marginBottom: '4px'
  },
  statusBoxIndicator: {
    display: 'flex',
    alignItems: 'center',
    gap: '8px'
  },
  dot: {
    width: '8px',
    height: '8px',
    borderRadius: '50%',
    display: 'inline-block'
  },
  navMenu: {
    display: 'flex',
    flexDirection: 'column',
    gap: '8px'
  },
  navBtn: {
    background: 'none',
    border: 'none',
    color: 'var(--text-secondary)',
    padding: '12px 16px',
    borderRadius: '8px',
    cursor: 'pointer',
    textAlign: 'left',
    fontFamily: 'var(--font-heading)',
    fontWeight: 500,
    fontSize: '0.9rem',
    display: 'flex',
    alignItems: 'center',
    gap: '10px',
    transition: 'var(--transition-fast)'
  },
  navBtnActive: {
    backgroundColor: 'rgba(99, 102, 241, 0.1)',
    color: '#fff',
    borderLeft: '3px solid var(--primary)',
    paddingLeft: '13px'
  },
  sidebarFooter: {
    marginTop: 'auto'
  },
  mainContent: {
    flex: 1,
    padding: '40px',
    overflowY: 'auto',
    maxHeight: '100vh'
  },
  panelSection: {
    maxWidth: '1000px',
    margin: '0 auto',
    display: 'flex',
    flexDirection: 'column',
    height: '100%'
  },
  panelHeader: {
    display: 'flex',
    justifyContent: 'space-between',
    alignItems: 'center',
    marginBottom: '24px'
  },
  panelTitle: {
    fontSize: '1.8rem',
    color: '#fff',
    fontWeight: 700
  },
  panelSubtitle: {
    fontSize: '0.9rem',
    color: 'var(--text-secondary)'
  },
  chatLog: {
    flex: 1,
    minHeight: '400px',
    maxHeight: '520px',
    overflowY: 'auto',
    padding: '24px',
    borderRadius: '12px',
    marginBottom: '16px',
    display: 'flex',
    flexDirection: 'column',
    gap: '16px'
  },
  chatBubbleContainer: {
    display: 'flex',
    gap: '12px',
    maxWidth: '85%',
    alignItems: 'flex-start'
  },
  chatAvatar: {
    width: '32px',
    height: '32px',
    borderRadius: '50%',
    display: 'flex',
    alignItems: 'center',
    justifyContent: 'center',
    fontSize: '1rem',
    color: '#fff',
    flexShrink: 0
  },
  chatBubble: {
    padding: '12px 16px',
    borderRadius: '12px',
    lineHeight: 1.4,
    maxWidth: '100%',
    wordBreak: 'break-word'
  },
  typingDot: {
    width: '6px',
    height: '6px',
    backgroundColor: 'var(--text-secondary)',
    borderRadius: '50%',
    display: 'inline-block',
    animation: 'pulse-glow 1s infinite alternate'
  },
  quickPrompts: {
    display: 'flex',
    flexWrap: 'wrap',
    gap: '8px',
    marginBottom: '16px'
  },
  promptChip: {
    background: 'rgba(255,255,255,0.03)',
    border: '1px solid var(--border-light)',
    color: 'var(--text-secondary)',
    padding: '6px 12px',
    borderRadius: '20px',
    cursor: 'pointer',
    fontSize: '0.8rem',
    transition: 'var(--transition-fast)'
  },
  chatInputContainer: {
    display: 'flex',
    gap: '12px'
  },
  gridTwoColumns: {
    display: 'grid',
    gridTemplateColumns: '1fr 1fr',
    gap: '24px',
    marginBottom: '24px'
  },
  panelCard: {
    padding: '24px',
    borderRadius: '12px'
  },
  cardTitle: {
    fontSize: '1.1rem',
    color: '#fff',
    marginBottom: '16px',
    borderBottom: '1px solid var(--border-light)',
    paddingBottom: '8px'
  },
  formGroup: {
    marginBottom: '16px'
  },
  formLabel: {
    display: 'block',
    fontSize: '0.85rem',
    color: 'var(--text-secondary)',
    marginBottom: '6px',
    fontWeight: 500
  },
  progressBarBg: {
    height: '8px',
    background: 'rgba(255,255,255,0.05)',
    borderRadius: '4px',
    overflow: 'hidden'
  },
  progressBarFill: {
    height: '100%',
    background: 'linear-gradient(90deg, var(--primary) 0%, var(--secondary) 100%)',
    borderRadius: '4px',
    transition: 'width 0.4s ease'
  },
  consoleLog: {
    backgroundColor: '#030712',
    border: '1px solid var(--border-light)',
    borderRadius: '8px',
    padding: '16px',
    height: '150px',
    overflowY: 'auto',
    color: '#34d399',
    fontFamily: 'monospace'
  },
  tableResponsive: {
    width: '100%',
    overflowX: 'auto'
  },
  datasetTable: {
    width: '100%',
    borderCollapse: 'collapse',
    textAlign: 'left'
  },
  tableHeaderRow: {
    borderBottom: '2px solid var(--border-light)'
  },
  tableHeaderCell: {
    padding: '12px 8px',
    color: 'var(--text-muted)',
    fontSize: '0.85rem',
    fontWeight: 600,
    textTransform: 'uppercase'
  },
  tableBodyRow: {
    borderBottom: '1px solid var(--border-light)',
    transition: 'background-color 0.2s ease',
    ':hover': {
      backgroundColor: 'rgba(255,255,255,0.01)'
    }
  },
  tableBodyCell: {
    padding: '14px 8px',
    fontSize: '0.9rem',
    verticalAlign: 'top'
  }
};
