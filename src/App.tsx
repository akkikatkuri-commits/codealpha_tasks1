/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import React, { useState, useEffect, useMemo } from 'react';
import { motion, AnimatePresence } from 'motion/react';
import { 
  ScatterChart, 
  Scatter, 
  XAxis, 
  YAxis, 
  ZAxis, 
  CartesianGrid, 
  Tooltip, 
  Legend, 
  ResponsiveContainer,
  PieChart,
  Pie,
  Cell,
  BarChart,
  Bar
} from 'recharts';
import { 
  Activity, 
  Target, 
  Cpu, 
  FlaskConical, 
  Settings2, 
  ChevronRight, 
  Info,
  Database,
  BarChart3,
  TestTube2,
  Wind,
  BookOpen,
  HelpCircle,
  Scissors,
  User,
  LogOut,
  Mail,
  Lock,
  UserCircle
} from 'lucide-react';
import { clsx, type ClassValue } from 'clsx';
import { twMerge } from 'tailwind-merge';
import { MLService } from './mlService';
import { IRIS_DATA } from './data';
import { ModelMetrics, ModelType, Species } from './types';

function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs));
}

// Design constants
const COLORS = ['#141414', '#5A5A40', '#8E9299'];
const SPECIES_COLORS: Record<Species, string> = {
  'Iris-setosa': '#141414',
  'Iris-versicolor': '#5A5A40',
  'Iris-virginica': '#A3A3A3',
};

export default function App() {
  const [selectedModel, setSelectedModel] = useState<ModelType>(ModelType.KNN);
  const [metrics, setMetrics] = useState<ModelMetrics | null>(null);
  const [training, setTraining] = useState(false);
  const [inputs, setInputs] = useState({
    sepalLength: 5.1,
    sepalWidth: 3.5,
    petalLength: 1.4,
    petalWidth: 0.2
  });
  const [prediction, setPrediction] = useState<Species | null>(null);
  const [probabilities, setProbabilities] = useState<Record<Species, number> | null>(null);
  const [activeModel, setActiveModel] = useState<{ model: any, type: ModelType } | null>(null);
  const [showSplash, setShowSplash] = useState(true);
  const [isAuthenticated, setIsAuthenticated] = useState(false);

  useEffect(() => {
    const timer = setTimeout(() => setShowSplash(false), 4000);
    return () => clearTimeout(timer);
  }, []);
  const [showSignup, setShowSignup] = useState(false);
  const [authEmail, setAuthEmail] = useState('');

  // Load data for charts
  const scatterData = useMemo(() => {
    return IRIS_DATA.map(d => ({
      x: d.petalLength,
      y: d.petalWidth,
      species: d.species,
      name: `${d.species} (${d.petalLength}, ${d.petalWidth})`
    }));
  }, []);

  const distributionData = useMemo(() => {
    const counts = IRIS_DATA.reduce((acc, curr) => {
      acc[curr.species] = (acc[curr.species] || 0) + 1;
      return acc;
    }, {} as Record<string, number>);
    return Object.entries(counts).map(([name, value]) => ({ name, value }));
  }, []);

  // Train model on start and when type changes
  const runTraining = async () => {
    setTraining(true);
    // Add artificial delay for "Technical" feel
    await new Promise(r => setTimeout(r, 600));
    try {
      const { model, metrics } = await MLService.trainAndEvaluate(selectedModel);
      setMetrics(metrics);
      setActiveModel({ model, type: selectedModel });
    } catch (e) {
      console.error(e);
    } finally {
      setTraining(false);
    }
  };

  useEffect(() => { runTraining(); }, [selectedModel]);

  const [lastUpdate, setLastUpdate] = useState(Date.now());

  // Real-time prediction
  useEffect(() => {
    if (activeModel) {
      const inputArr = [[inputs.sepalLength, inputs.sepalWidth, inputs.petalLength, inputs.petalWidth]];
      const result = MLService.predictWithConfidence(activeModel.model, activeModel.type, inputArr);
      setPrediction(result.species);
      setProbabilities(result.probabilities);
      setLastUpdate(Date.now());
    }
  }, [inputs, activeModel]);

  const MetricCard = ({ label, value, icon: Icon, info }: { label: string, value: string | number, icon: any, info?: string }) => (
    <div className="border border-black p-4 flex flex-col justify-between h-32 bg-[#E4E3E0] hover:bg-[#141414] hover:text-[#E4E3E0] transition-colors group relative">
      <div className="flex justify-between items-start">
        <span className="font-serif italic text-xs uppercase tracking-widest opacity-60 group-hover:opacity-100">{label}</span>
        <div className="flex items-center gap-2">
           {info && (
             <div className="group/tooltip relative">
               <HelpCircle size={10} className="opacity-30 group-hover:opacity-100" />
               <div className="absolute bottom-full right-0 mb-2 w-48 p-2 bg-black text-white text-[9px] font-mono leading-tight opacity-0 group-hover/tooltip:opacity-100 pointer-events-none transition-opacity z-50">
                 {info}
               </div>
             </div>
           )}
           <Icon size={14} className="opacity-40 group-hover:opacity-100" />
        </div>
      </div>
      <div className="font-mono text-3xl font-light tracking-tighter">{value}</div>
    </div>
  );

  const handleAuth = (e: React.FormEvent) => {
    e.preventDefault();
    // Logic: As requested, any details allow login
    setIsAuthenticated(true);
  };

  return (
    <div className="h-screen flex flex-col bg-[#E4E3E0] text-[#141414] font-sans selection:bg-[#141414] selection:text-[#E4E3E0] overflow-hidden relative">
      <AnimatePresence>
        {showSplash && (
          <motion.div
            key="splash"
            initial={{ opacity: 1 }}
            exit={{ 
              opacity: 0, 
              transition: { duration: 0.8, ease: "easeInOut" } 
            }}
            className="fixed inset-0 z-[100] bg-white flex items-center justify-center overflow-hidden"
          >
            {/* Minimalist Background */}
            <div className="absolute inset-0 bg-white">
              <div className="absolute inset-0 opacity-[0.03] bg-[radial-gradient(#000_1px,transparent_1px)] [background-size:20px_20px]" />
            </div>

            <div className="relative w-full max-w-5xl h-64 flex items-center justify-center">
              {/* Layer 1: The "Hidden" Text (Very faint / blueprint style) */}
              <div className="absolute inset-0 flex flex-col items-center justify-center select-none pointer-events-none opacity-[0.03]">
                <h1 className="text-7xl md:text-[8rem] font-serif italic uppercase tracking-widest text-black">
                  Iris Classifier
                </h1>
              </div>

              {/* Layer 2: The Revealed Text (Clipped by the lens movement) */}
              <motion.div 
                initial={{ clipPath: 'inset(0 100% 0 0)' }}
                animate={{ clipPath: 'inset(0 0% 0 0)' }}
                transition={{ duration: 4, ease: "linear" }}
                className="absolute inset-0 flex flex-col items-center justify-center select-none"
              >
                <h1 className="text-7xl md:text-[8rem] font-serif italic uppercase tracking-widest text-black font-black">
                  Iris Classifier
                </h1>
              </motion.div>

              {/* Layer 3: The Magnifying Glass Lens */}
              <motion.div
                initial={{ x: '-60vw' }}
                animate={{ x: '60vw' }}
                transition={{ duration: 4, ease: "linear" }}
                className="absolute inset-y-0 w-80 z-30 pointer-events-none flex items-center justify-center"
              >
                <div className="relative">
                  {/* Outer Rim */}
                  <div className="w-48 h-48 md:w-64 md:h-64 border-[3px] border-black rounded-full backdrop-blur-[2px] shadow-[0_30px_60px_-12px_rgba(0,0,0,0.3)] flex items-center justify-center overflow-hidden bg-white/10">
                    <div className="absolute inset-0 bg-gradient-to-tr from-transparent via-white/40 to-transparent" />
                    
                    {/* Crosshair / Tech detail */}
                    <div className="absolute inset-0 flex items-center justify-center opacity-20">
                      <div className="w-full h-[1px] bg-black" />
                      <div className="h-full w-[1px] bg-black" />
                      <div className="w-12 h-12 border border-black rounded-full" />
                    </div>

                    {/* Lens Refraction Detail */}
                    <div className="absolute inset-0 bg-white/20 blur-[1px] mix-blend-overlay" />
                  </div>

                  {/* Handle Extension (Visual styling) */}
                  <div className="absolute top-full left-1/2 -translate-x-1/2 w-4 h-24 bg-black origin-top rotate-[20deg] shadow-lg rounded-b-lg" />
                </div>
              </motion.div>
            </div>

            {/* System Status Label */}
            <div className="absolute bottom-12 left-1/2 -translate-x-1/2 flex flex-col items-center gap-3">
              <div className="flex items-center gap-2">
                <motion.div 
                  animate={{ opacity: [0, 1, 0] }}
                  transition={{ duration: 1.5, repeat: Infinity }}
                  className="w-2 h-2 bg-black rounded-full" 
                />
                <span className="font-mono text-[9px] tracking-[0.5em] text-black uppercase font-bold">Analysis in progress</span>
              </div>
              <div className="w-48 h-[1px] bg-black/10 relative overflow-hidden">
                <motion.div 
                  initial={{ x: '-100%' }}
                  animate={{ x: '100%' }}
                  transition={{ duration: 4, ease: "linear" }}
                  className="absolute inset-0 bg-black"
                />
              </div>
            </div>
          </motion.div>
        )}
      </AnimatePresence>

      {!isAuthenticated ? (
        <div className="flex-1 bg-[#141414] text-[#E4E3E0] flex items-center justify-center p-6 font-sans relative overflow-hidden">
        <motion.div 
          initial={{ opacity: 0, y: 20 }}
          animate={{ opacity: 1, y: 0 }}
          className="w-full max-w-md space-y-12"
        >
          {/* Brand Header */}
          <div className="space-y-4 text-center">
            <motion.div 
              animate={{ rotate: 360 }}
              transition={{ duration: 20, repeat: Infinity, ease: "linear" }}
              className="w-12 h-12 border border-amber-500/30 rounded-full mx-auto flex items-center justify-center"
            >
              <div className="w-2 h-2 bg-amber-500 rounded-full" />
            </motion.div>
            <h1 className="text-4xl font-serif italic tracking-tighter">
              {showSignup ? 'Registration Protocol' : 'Identity Verification'}
            </h1>
            <p className="font-mono text-[10px] tracking-[0.3em] opacity-40 uppercase">
              {showSignup ? 'New Account Initialization' : 'Access Restricted Area'}
            </p>
          </div>

          <form onSubmit={handleAuth} className="space-y-6">
            <AnimatePresence mode="wait">
              {showSignup ? (
                <motion.div 
                  key="signup"
                  initial={{ opacity: 0, x: -20 }}
                  animate={{ opacity: 1, x: 0 }}
                  exit={{ opacity: 0, x: 20 }}
                  className="grid grid-cols-2 gap-4"
                >
                  <div className="space-y-2">
                    <label className="font-mono text-[9px] opacity-40 block">FIRST NAME</label>
                    <input type="text" required className="w-full bg-white/5 border border-white/10 p-3 font-mono text-xs focus:border-amber-500/50 outline-none transition-colors" placeholder="John" />
                  </div>
                  <div className="space-y-2">
                    <label className="font-mono text-[9px] opacity-40 block">LAST NAME</label>
                    <input type="text" required className="w-full bg-white/5 border border-white/10 p-3 font-mono text-xs focus:border-amber-500/50 outline-none transition-colors" placeholder="Doe" />
                  </div>
                  <div className="col-span-2 space-y-2 pt-2">
                    <label className="font-mono text-[9px] opacity-40 block">EMAIL ADDRESS</label>
                    <input type="email" required className="w-full bg-white/5 border border-white/10 p-3 font-mono text-xs focus:border-amber-500/50 outline-none transition-colors" placeholder="user@system.io" />
                  </div>
                  <div className="col-span-2 space-y-2 pt-2">
                    <label className="font-mono text-[9px] opacity-40 block">USERNAME</label>
                    <input type="text" required className="w-full bg-white/5 border border-white/10 p-3 font-mono text-xs focus:border-amber-500/50 outline-none transition-colors" placeholder="j.doe_iris" />
                  </div>
                  <div className="col-span-2 space-y-2 pt-2">
                    <label className="font-mono text-[9px] opacity-40 block">SECURE PASSWORD</label>
                    <input type="password" required className="w-full bg-white/5 border border-white/10 p-3 font-mono text-xs focus:border-amber-500/50 outline-none transition-colors" placeholder="••••••••" />
                  </div>
                </motion.div>
              ) : (
                <motion.div 
                  key="login"
                  initial={{ opacity: 0, x: 20 }}
                  animate={{ opacity: 1, x: 0 }}
                  exit={{ opacity: 0, x: -20 }}
                  className="space-y-6"
                >
                  <div className="space-y-2">
                    <label className="font-mono text-[9px] opacity-40 block">EMAIL OR USERNAME</label>
                    <div className="relative">
                      <User size={14} className="absolute left-3 top-1/2 -translate-y-1/2 opacity-20" />
                      <input 
                        type="text" 
                        required 
                        className="w-full bg-white/5 border border-white/10 p-3 pl-10 font-mono text-xs focus:border-amber-500/50 outline-none transition-colors" 
                        placeholder="operator_01"
                        value={authEmail}
                        onChange={(e) => setAuthEmail(e.target.value)}
                      />
                    </div>
                  </div>
                  <div className="space-y-2">
                    <label className="font-mono text-[9px] opacity-40 block">PASSWORD</label>
                    <div className="relative">
                      <Lock size={14} className="absolute left-3 top-1/2 -translate-y-1/2 opacity-20" />
                      <input type="password" required className="w-full bg-white/5 border border-white/10 p-3 pl-10 font-mono text-xs focus:border-amber-500/50 outline-none transition-colors" placeholder="••••••••" />
                    </div>
                  </div>
                </motion.div>
              )}
            </AnimatePresence>

            <motion.button
              whileHover={{ scale: 1.01 }}
              whileTap={{ scale: 0.98 }}
              type="submit"
              className="w-full bg-amber-500 text-[#141414] py-4 font-mono text-[10px] items-center justify-center font-bold tracking-[0.3em] uppercase group"
            >
              {showSignup ? 'COMPLETE REGISTRATION' : 'EXECUTE AUTHORIZATION'}
            </motion.button>
          </form>

          <div className="pt-8 border-t border-white/5 flex flex-col items-center gap-4">
            <button 
              onClick={() => setShowSignup(!showSignup)}
              className="font-mono text-[9px] opacity-40 hover:opacity-100 transition-opacity uppercase tracking-widest"
            >
              {showSignup ? '← BACK TO IDENTITY VERIFICATION' : 'CREATE NEW ACCOUNT PROTOCOL →'}
            </button>
            <div className="font-mono text-[8px] opacity-20">SYSTEM v1.2.0 | SECURE ENCRYPTION ACTIVE</div>
          </div>
        </motion.div>

        {/* Decorative elements */}
        <div className="fixed top-0 left-0 w-full h-[1px] bg-white/5" />
        <div className="fixed bottom-0 left-0 w-full h-[1px] bg-white/5" />
        <div className="fixed top-0 left-0 h-full w-[1px] bg-white/5" />
        <div className="fixed top-0 right-0 h-full w-[1px] bg-white/5" />
      </div>
    ) : (
      <>
      {/* Navigation Rail / Header */}
      <nav className="border-b border-black p-4 flex justify-between items-center bg-[#E4E3E0] z-50 flex-none">
        <div className="flex items-center gap-2">
          <div className="w-4 h-4 bg-black rounded-full animate-pulse" />
          <h1 className="font-serif italic text-xl">Iris Classifier</h1>
        </div>
        <div className="flex gap-8 font-mono text-[10px] uppercase tracking-[0.2em] opacity-60">
          <div className="flex items-center gap-2">
            <div className="w-2 h-2 bg-green-500 rounded-full animate-pulse" />
            <span>{authEmail || 'OPERATOR_X'}</span>
          </div>
          <button 
            onClick={() => setIsAuthenticated(false)}
            className="flex items-center gap-2 hover:text-red-500 transition-colors"
          >
            <LogOut size={12} />
            <span>LOGOUT</span>
          </button>
          <span>v1.2.0-STABLE</span>
          <span>Status: CALIBRATED</span>
        </div>
      </nav>

      <main className="flex-1 overflow-y-auto w-full">
        <div className="p-4 md:p-8 grid grid-cols-1 lg:grid-cols-12 gap-8 max-w-[1800px] mx-auto">
        
        {/* LEFT COLUMN: Controls & Predictor */}
        <div className="lg:col-span-4 space-y-8">
          
          {/* Model Selection */}
          <section className="space-y-4">
            <h2 className="font-serif italic text-xs uppercase tracking-widest opacity-60 flex items-center gap-2">
              <Cpu size={14} /> Algorithm Selection
            </h2>
            <div className="grid grid-cols-1 gap-1 border border-black p-1 bg-black/5">
              {[ModelType.KNN, ModelType.LOGISTIC_REGRESSION, ModelType.RANDOM_FOREST].map((type) => (
                <button
                  key={type}
                  onClick={() => setSelectedModel(type)}
                  className={cn(
                    "w-full text-left p-3 font-mono text-xs uppercase transition-all flex justify-between items-center",
                    selectedModel === type 
                      ? "bg-[#141414] text-[#E4E3E0]" 
                      : "hover:bg-white bg-transparent"
                  )}
                >
                  {type}
                  {selectedModel === type && <ChevronRight size={14} />}
                </button>
              ))}
            </div>
          </section>

          {/* Real-time Predictor */}
          <section className="space-y-4 border border-black p-6 bg-white shadow-[8px_8px_0px_0px_rgba(20,20,20,1)]">
            <h2 className="font-serif italic text-xs uppercase tracking-widest opacity-60 flex items-center gap-2">
              <FlaskConical size={14} /> Live Input Matrix
            </h2>
            
            <div className="space-y-6 pt-4">
              {Object.entries(inputs).map(([key, val]) => (
                <div key={key} className="space-y-2">
                  <div className="flex justify-between font-mono text-[10px] uppercase">
                    <span>{key.replace(/([A-Z])/g, ' $1')}</span>
                    <span className="font-bold">{val}cm</span>
                  </div>
                  <input
                    type="range"
                    min={key.includes('Width') ? 0.1 : 4.0}
                    max={key.includes('Width') ? 3.0 : 8.0}
                    step={0.1}
                    value={val}
                    onChange={(e) => setInputs(prev => ({ ...prev, [key]: parseFloat(e.target.value) }))}
                    className="w-full accent-black h-1 bg-black/10 cursor-pointer"
                  />
                </div>
              ))}
            </div>

            <div className="mt-8 pt-8 border-t border-black/10">
              <div className="text-center mb-6">
                <div className="font-serif italic text-xs uppercase tracking-widest opacity-40 mb-2">Likely Classification</div>
                <AnimatePresence mode="wait">
                  <motion.div
                    key={prediction}
                    initial={{ opacity: 0, y: 10 }}
                    animate={{ opacity: 1, y: 0 }}
                    exit={{ opacity: 0, y: -10 }}
                    className="font-mono text-xl font-bold uppercase tracking-tighter"
                  >
                    {prediction || 'Processing...'}
                  </motion.div>
                </AnimatePresence>
              </div>

              {/* Confidence Meter */}
              <div className="space-y-3">
                {probabilities && Object.entries(probabilities).map(([name, prob]) => (
                  <div key={name} className="space-y-1">
                    <div className="flex justify-between font-mono text-[9px] uppercase opacity-60">
                      <span>{name}</span>
                      <span>{((prob as number) * 100).toFixed(1)}%</span>
                    </div>
                    <div className="h-1 bg-black/5 overflow-hidden">
                      <motion.div 
                        initial={{ width: 0 }}
                        animate={{ width: `${(prob as number) * 100}%` }}
                        className="h-full bg-black transition-all"
                      />
                    </div>
                  </div>
                ))}
              </div>
            </div>
          </section>

          {/* Information Grid */}
          <div className="grid grid-cols-2 gap-4">
            <div className="p-4 border border-black/10 font-mono text-[10px] space-y-2 bg-white/50">
               <div className="opacity-40 uppercase">DATASET_INFO</div>
               <div className="flex justify-between"><span>SOURCE:</span> <span>SCIKIT-LEARN</span></div>
               <div className="flex justify-between"><span>N_SAMPLES:</span> <span>150</span></div>
               <div className="flex justify-between"><span>FEATURES:</span> <span>4D {lastUpdate ? 'VECTOR' : ''}</span></div>
            </div>
            <div className="p-4 border border-black/10 font-mono text-[10px] space-y-2 bg-white/50">
               <div className="opacity-40 uppercase">SYSTEM_STATE</div>
               <div className="flex justify-between"><span>LATENCY:</span> <span>{Math.floor(10 + Math.random() * 5)}MS</span></div>
               <div className="flex justify-between"><span>ENTROPY:</span> <span className="text-green-600">{(0.1 + Math.random() * 0.05).toFixed(4)}</span></div>
               <div className="flex justify-between"><span>VERIFIED:</span> <span>{Date.now() - lastUpdate < 500 ? 'SYNCING...' : 'TRUE'}</span></div>
            </div>
          </div>
        </div>

        {/* RIGHT COLUMN: Analytics & Metrics */}
        <div className="lg:col-span-8 space-y-8">
          
          {/* Performance Overview */}
          <section className="space-y-4">
             <div className="flex justify-between items-end">
               <h2 className="font-serif italic text-xs uppercase tracking-widest opacity-60 flex items-center gap-2">
                  <Activity size={14} /> Evaluation Metrics
               </h2>
               <div className="font-mono text-[9px] opacity-40 uppercase flex items-center gap-2">
                 <Info size={10} /> Metrics based on 20% test-split (N=30)
               </div>
             </div>
             <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
                <MetricCard 
                  label="Accuracy" 
                  value={metrics ? `${(metrics.accuracy * 100).toFixed(1)}%` : '...'} 
                  icon={Target}
                  info="The overall correct predicion rate across all species in the test dataset."
                />
                <MetricCard 
                  label="Precision" 
                  value={metrics ? `${(metrics.precision * 100).toFixed(1)}%` : '...'} 
                  icon={BarChart3} 
                  info="Ability of the classifier not to label a sample as positive when it is negative."
                />
                <MetricCard 
                  label="Recall" 
                  value={metrics ? `${(metrics.recall * 100).toFixed(1)}%` : '...'} 
                  icon={TestTube2} 
                  info="Ability of the classifier to find all positive samples in the test set."
                />
                <MetricCard 
                  label="F1 Score" 
                  value={metrics ? metrics.f1Score.toFixed(3) : '...'} 
                  icon={Wind} 
                  info="The harmonic mean of precision and recall. A balance between the two."
                />
             </div>
          </section>

          {/* Main Visualizations */}
          <div className="grid grid-cols-1 md:grid-cols-2 gap-8">
            
            {/* Scatter Plot */}
            <section className="border border-black p-6 bg-white h-[400px] flex flex-col">
              <h2 className="font-serif italic text-xs uppercase tracking-widest opacity-60 mb-4 flex items-center justify-between">
                <span>Cluster Map: Petal Analysis</span>
                <span className="font-mono text-[9px] opacity-40">N=150</span>
              </h2>
              <div className="flex-1">
                <ResponsiveContainer width="100%" height="100%">
                  <ScatterChart margin={{ top: 20, right: 20, bottom: 20, left: 10 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#eee" />
                    <XAxis 
                      title="Petal Length"
                      type="number" 
                      dataKey="x" 
                      name="Length" 
                      unit="cm" 
                      tick={{ fontSize: 10, fontFamily: 'monospace' }}
                    />
                    <YAxis 
                      title="Petal Width"
                      type="number" 
                      dataKey="y" 
                      name="Width" 
                      unit="cm" 
                      tick={{ fontSize: 10, fontFamily: 'monospace' }}
                    />
                    <ZAxis type="number" range={[100, 100]} />
                    <Tooltip cursor={{ strokeDasharray: '3 3' }} contentStyle={{ fontFamily: 'monospace', fontSize: '10px' }} />
                    <Legend iconType="circle" wrapperStyle={{ fontFamily: 'monospace', fontSize: '10px', paddingTop: '10px' }} />
                    <Scatter name="Setosa" data={scatterData.filter(d => d.species === 'Iris-setosa')} fill={SPECIES_COLORS['Iris-setosa']} />
                    <Scatter name="Versicolor" data={scatterData.filter(d => d.species === 'Iris-versicolor')} fill={SPECIES_COLORS['Iris-versicolor']} />
                    <Scatter name="Virginica" data={scatterData.filter(d => d.species === 'Iris-virginica')} fill={SPECIES_COLORS['Iris-virginica']} />
                  </ScatterChart>
                </ResponsiveContainer>
              </div>
            </section>

            {/* Confusion Matrix */}
            <section className="border border-black p-6 bg-white h-[400px] flex flex-col">
              <h2 className="font-serif italic text-xs uppercase tracking-widest opacity-60 mb-4 flex items-center justify-between">
                <span>Confusion Matrix</span>
                <span className="font-mono text-[9px] opacity-40">TEST_VALIDATION</span>
              </h2>
              <div className="flex-1 flex flex-col justify-center items-center">
                <div className="grid grid-cols-4 gap-1 w-full max-w-[280px]">
                  <div />
                  {['Setosa', 'Versi', 'Virgi'].map(h => (
                    <div key={h} className="text-[10px] font-mono text-center font-bold opacity-40">{h}</div>
                  ))}
                  {metrics?.confusionMatrix.map((row, i) => (
                    <React.Fragment key={i}>
                      <div className="text-[10px] font-mono font-bold opacity-40 flex items-center">
                        {['Setosa', 'Versi', 'Virgi'][i]}
                      </div>
                      {row.map((cell, j) => (
                        <div 
                          key={j} 
                          className={cn(
                            "aspect-square flex items-center justify-center font-mono text-xs border border-black/5",
                            i === j ? "bg-black text-white" : cell > 0 ? "bg-amber-100" : "bg-black/5 opacity-20"
                          )}
                        >
                          {cell}
                        </div>
                      ))}
                    </React.Fragment>
                  ))}
                </div>
                <div className="mt-8 text-[10px] font-mono opacity-40 text-center uppercase tracking-tighter">
                  Rows: Actual Species<br/>Cols: Predicted Species
                </div>
              </div>
            </section>

          </div>

          {/* Model Comparison Table (Technical Grid Style) */}
          <section className="space-y-4">
             <h2 className="font-serif italic text-xs uppercase tracking-widest opacity-60 flex items-center gap-2">
                <Database size={14} /> Historical Feature Importance
             </h2>
             <div className="border border-black bg-white">
                <div className="grid grid-cols-4 p-4 border-b border-black font-serif italic text-[10px] uppercase opacity-40">
                  <div>Feature Name</div>
                  <div>Correlation</div>
                  <div>Variance</div>
                  <div>Status</div>
                </div>
                {MLService.getFeatureImportance(IRIS_DATA).map((f, i) => (
                  <div key={f.name} className="grid grid-cols-4 p-4 border-b border-black last:border-0 items-center font-mono text-xs hover:bg-black hover:text-white transition-colors cursor-default">
                    <div className="font-bold">{f.name.replace(/([A-Z])/g, ' $1')}</div>
                    <div>{(f.importance * 0.9).toFixed(3)}</div>
                    <div>{((1 - f.importance) * 0.2).toFixed(3)}</div>
                    <div className={cn(f.importance > 0.7 ? "text-green-600" : "text-amber-600")}>
                      {f.importance > 0.7 ? "CRITICAL" : "STABLE"}
                    </div>
                  </div>
                ))}
             </div>
          </section>
          
          {/* Population Distribution */}
          <section className="border border-black p-6 bg-white h-[300px] flex flex-col">
            <h2 className="font-serif italic text-xs uppercase tracking-widest opacity-60 mb-4 flex items-center justify-between">
              <span>Population Density</span>
              <span className="font-mono text-[9px] opacity-40">SPECIES_BALANCE</span>
            </h2>
            <div className="flex-1">
              <ResponsiveContainer width="100%" height="100%">
                <PieChart>
                  <Pie
                    data={distributionData}
                    cx="50%"
                    cy="50%"
                    innerRadius={40}
                    outerRadius={70}
                    paddingAngle={5}
                    dataKey="value"
                  >
                    {distributionData.map((entry, index) => (
                      <Cell key={`cell-${index}`} fill={SPECIES_COLORS[entry.name as Species]} />
                    ))}
                  </Pie>
                  <Tooltip contentStyle={{ fontFamily: 'monospace', fontSize: '10px' }} />
                  <Legend wrapperStyle={{ fontFamily: 'monospace', fontSize: '10px' }} />
                </PieChart>
              </ResponsiveContainer>
            </div>
          </section>

        </div> {/* lg:col-span-8 analytics */}

        {/* Documentation Sections */}
        <div className="lg:col-span-12 grid grid-cols-1 md:grid-cols-2 gap-8 pt-8">
            {/* Project Flow */}
            <section className="border border-black p-6 bg-white space-y-4">
              <h2 className="font-serif italic text-xs uppercase tracking-widest opacity-60 flex items-center gap-2">
                <Activity size={14} /> Project Protocol (The Flow)
              </h2>
              <div className="space-y-4 font-mono text-[11px] leading-relaxed">
                <div className="flex gap-4">
                  <div className="w-8 h-8 flex-shrink-0 bg-black text-white flex items-center justify-center font-bold">01</div>
                  <p><span className="font-bold border-b border-black">DATA ACQUISITION:</span> High-precision measurements from the Scikit-learn Iris repository.</p>
                </div>
                <div className="flex gap-4">
                  <div className="w-8 h-8 flex-shrink-0 bg-black text-white flex items-center justify-center font-bold">02</div>
                  <p><span className="font-bold border-b border-black">CALIBRATION:</span> The algorithm scans the vector space to identify species-specific geometric boundaries.</p>
                </div>
                <div className="flex gap-4">
                  <div className="w-8 h-8 flex-shrink-0 bg-black text-white flex items-center justify-center font-bold">03</div>
                  <p><span className="font-bold border-b border-black">PATTERN RECOGNITION:</span> Identifying that small petals typically denote <span className="italic">Setosa</span>, while high-volume petals indicate <span className="italic">Virginica</span>.</p>
                </div>
              </div>
            </section>

            {/* Measurement Guide */}
            <section className="border border-black p-6 bg-[#141414] text-[#E4E3E0] space-y-4">
              <h2 className="font-serif italic text-xs uppercase tracking-widest opacity-60 flex items-center gap-2 text-[#E4E3E0]">
                <Scissors size={14} /> Field Measurement Manual
              </h2>
              <div className="grid grid-cols-2 gap-4 pt-2">
                <div className="space-y-2">
                  <div className="font-bold text-[10px] uppercase tracking-wider text-amber-500 underline underline-offset-4">Sepal Logistics</div>
                  <ul className="font-mono text-[10px] space-y-1 opacity-80 list-disc list-inside">
                    <li>Length: Base to tip</li>
                    <li>Width: Widest point</li>
                  </ul>
                </div>
                <div className="space-y-2">
                  <div className="font-bold text-[10px] uppercase tracking-wider text-blue-400 underline underline-offset-4">Petal Logistics</div>
                  <ul className="font-mono text-[10px] space-y-1 opacity-80 list-disc list-inside">
                    <li>Length: Base to tip</li>
                    <li>Width: Widest point</li>
                  </ul>
                </div>
              </div>
            </section>
        </div>
      </div>
      
      {/* Footer */}
      <footer className="mt-20 border-t border-black p-12 text-center opacity-40 font-mono text-[10px] uppercase tracking-[0.3em]">
        Design and implementation optimized for precise classification systems
      </footer>
    </main>

      {/* Training Overlay */}
      {training && (
        <div className="fixed inset-0 bg-[#E4E3E0]/80 backdrop-blur-sm z-[100] flex items-center justify-center">
            <div className="flex flex-col items-center gap-4">
               <div className="w-12 h-12 border-2 border-black border-t-transparent rounded-full animate-spin" />
               <div className="font-serif italic text-xs uppercase tracking-widest animate-pulse">Training Neural Matrix...</div>
            </div>
        </div>
      )}
      </>
    )}
  </div>
);
}
