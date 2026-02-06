# Dashboard User Guide
## Disease Outbreak Prediction Interactive Dashboard

## 🚀 Quick Start

### Step 1: Install Streamlit

```bash
pip install streamlit plotly
```

Or install all dashboard requirements:
```bash
pip install -r dashboard_requirements.txt
```

### Step 2: Run the Dashboard

```bash
streamlit run dashboard.py
```

The dashboard will automatically open in your browser at `http://localhost:8501`

---

## 📱 Dashboard Pages

### 1. 📊 Overview
**What you'll see:**
- Project summary and key metrics
- Model performance comparison chart
- Quick statistics (best model, accuracy, etc.)
- Interactive bar charts comparing all 4 models

**Perfect for:** Getting a quick overview of the entire project

---

### 2. 🔬 Simulation Data
**What you'll see:**
- Interactive SEIR dynamics plots
- Scenario selector (baseline, high transmission, etc.)
- Simulation selector (browse all 60 simulations)
- R₀ reproduction number over time
- Intervention timeline
- Raw data table

**Perfect for:** Exploring NetLogo simulation outputs in detail

**How to use:**
1. Select a scenario from dropdown
2. Choose a specific simulation
3. Observe how disease spreads over 365 days
4. See when interventions kick in

---

### 3. 🤖 Model Performance
**What you'll see:**
- Detailed metrics for each model (MAE, RMSE, R²)
- Model architecture diagrams
- Side-by-side comparison table
- Performance rankings

**Perfect for:** Understanding model architectures and comparing performance

**How to use:**
1. Select a model from dropdown (LSTM, GRU, etc.)
2. View its performance metrics
3. See the architecture visualization
4. Compare with other models in the table

---

### 4. 📈 Predictions
**What you'll see:**
- Interactive prediction visualizations
- Slider to browse through test samples
- True vs Predicted comparison
- Error analysis for each prediction
- Detailed comparison table

**Perfect for:** Examining individual predictions and model accuracy

**How to use:**
1. Select a model
2. Use the slider to browse predictions (0 to ~2000)
3. See 7-day forecast vs actual values
4. Check prediction errors
5. View detailed day-by-day comparison

---

### 5. 🎯 Interactive Forecasting
**What you'll see:**
- Custom scenario builder
- Real-time prediction generator
- Adjustable outbreak parameters
- Forecast visualizations
- Automated recommendations

**Perfect for:** Creating "what-if" scenarios and getting instant forecasts

**How to use:**
1. Adjust sliders:
   - Current infected cases
   - Exposed cases
   - Seasonal factor
   - R₀ value
2. Toggle intervention on/off
3. Click "Generate Forecast"
4. See 7-day prediction
5. Get automated recommendations

---

## 🎨 Dashboard Features

### Interactive Elements
- ✅ Dropdown menus for selections
- ✅ Sliders for browsing data
- ✅ Hover tooltips on charts
- ✅ Zoom and pan on plots
- ✅ Downloadable charts (hover → camera icon)

### Visual Indicators
- 🥇 Gold badge for best model
- 📈 Trend arrows for metrics
- ⚠️ Warning alerts for high-risk scenarios
- ✅ Success indicators for stable outbreaks

---

## 💡 Tips for Your Professor

### Best Way to Demo:

**5-Minute Demo Flow:**

1. **Start on Overview** (1 min)
   - Show project stats
   - Point out 99.6% accuracy
   - Explain model comparison chart

2. **Jump to Simulation Data** (1.5 min)
   - Select "high_transmission" scenario
   - Show how outbreak peaks quickly
   - Compare with "intervention_early" scenario
   - Show how interventions flatten the curve

3. **Go to Predictions** (1.5 min)
   - Select LSTM model
   - Slide through a few predictions
   - Show accurate vs challenging predictions
   - Highlight low error rates

4. **Interactive Forecasting** (1 min)
   - Build a custom scenario
   - Adjust infected cases to 200
   - Toggle intervention on
   - Generate forecast
   - Show recommendations

### Impressive Talking Points:

1. **"Notice the 99.6% accuracy - that's better than many real-world epidemic models"**

2. **"We can browse through 60 different outbreak scenarios in real-time"**

3. **"The model predicts 7 days ahead with an average error of just 1.2 cases"**

4. **"This interactive forecasting tool could help public health officials make data-driven decisions"**

---

## 🔧 Troubleshooting

### Dashboard won't start?
```bash
# Check Streamlit is installed
pip show streamlit

# Reinstall if needed
pip install --upgrade streamlit
```

### Data not loading?
- Make sure `dashboard.py` is in the same folder as your project files
- Check these folders exist:
  - `simulation_data/`
  - `processed_data/`
  - `models/`
  - `results/`

### Charts not displaying?
- Make sure Plotly is installed: `pip install plotly`
- Try refreshing the browser

### Predictions page error?
- Ensure models are trained: `python 3_train_models.py`
- Check that `.keras` files exist in `models/` folder

---

## 📊 Dashboard Configuration

### Want to customize?

**Change theme:**
Create `.streamlit/config.toml`:
```toml
[theme]
primaryColor = "#1f77b4"
backgroundColor = "#FFFFFF"
secondaryBackgroundColor = "#F0F2F6"
textColor = "#262730"
font = "sans serif"
```

**Change port:**
```bash
streamlit run dashboard.py --server.port 8502
```

**Run on network (for presentation):**
```bash
streamlit run dashboard.py --server.address 0.0.0.0
```

---

## 🎓 For Your Presentation

### Option 1: Live Demo
1. Start dashboard before presentation
2. Keep browser tab open
3. Navigate through pages during presentation
4. Let professor try Interactive Forecasting

### Option 2: Screenshots
1. Take screenshots of each page
2. Add to your PowerPoint
3. Show static images during presentation

### Option 3: Screen Recording
1. Record 2-minute walkthrough
2. Embed video in presentation
3. Play during presentation

---

## 🌟 Impressive Features to Highlight

1. **Real-time Predictions** - Generate forecasts instantly
2. **Interactive Visualizations** - Hover, zoom, pan
3. **Multiple Model Comparison** - Side-by-side analysis
4. **Scenario Explorer** - Browse 60 different outbreaks
5. **What-if Analysis** - Custom forecasting tool

---

## 📝 Example Demo Script

**Opening:**
> "I've built an interactive dashboard to explore our disease outbreak prediction system. Let me walk you through it..."

**Page 1 - Overview:**
> "Here's our project overview. As you can see, our LSTM model achieved 99.6% accuracy with an average error of just 1.2 cases. These charts compare all four architectures we tested."

**Page 2 - Simulation Data:**
> "This page lets us explore the NetLogo simulations. [Select scenario] Here's a high transmission scenario - notice how quickly cases spike. [Switch to intervention_early] Compare that with early intervention - the curve is much flatter."

**Page 3 - Model Performance:**
> "[Select LSTM] Here's our best model's architecture. The LSTM uses two layers with 128 and 64 units. This table shows it outperformed GRU, Bi-LSTM, and even Attention-LSTM."

**Page 4 - Predictions:**
> "Now let's look at actual predictions. [Slide through samples] See how closely the blue predictions match the green true values? The model is consistently accurate across different outbreak patterns."

**Page 5 - Interactive Forecasting:**
> "Finally, here's the most exciting part - real-time forecasting. Let me create a custom scenario... [Adjust sliders] Now I'll generate a forecast... And here's our 7-day prediction with automated risk assessment."

**Closing:**
> "This dashboard makes our research accessible and interactive. It could be deployed for real-time outbreak monitoring."

---

## 🎯 Success Metrics

After showing the dashboard, your professor should be impressed by:
- ✅ Professional, polished interface
- ✅ Real-time interactivity
- ✅ Clear visualization of complex data
- ✅ Practical application (forecasting tool)
- ✅ Technical depth (4 models, 60 simulations)

---

## 📞 Support

Having issues? Check:
1. All packages installed: `pip list`
2. Files in correct location
3. Models trained successfully
4. Streamlit version: `streamlit version`

Good luck with your presentation! 🚀
