import json
import os
import joblib
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

st.set_page_config(page_title='Hotel Booking Cancellation Predictor', page_icon='🏨', layout='wide')

with open('model_info.json') as f:
    info = json.load(f)

@st.cache_data
def load_data():
    return pd.read_csv('dashboard_data.csv')

@st.cache_resource(show_spinner='Training the Random Forest model (first load only)...')
def load_model(features):
    if os.path.exists('best_model.pkl'):
        return joblib.load('best_model.pkl'), None
    features = list(features)
    df = load_data()
    train_df, test_df = train_test_split(df, test_size=0.2, stratify=df['is_canceled'], random_state=42)
    cat_features = [c for c in features if not pd.api.types.is_numeric_dtype(df[c])]
    num_features = [c for c in features if c not in cat_features]
    prep = ColumnTransformer([('cat', OneHotEncoder(handle_unknown='ignore'), cat_features),
                              ('num', 'passthrough', num_features)])
    model = Pipeline([('prep', prep), ('model', RandomForestClassifier(n_estimators=150, min_samples_leaf=5, n_jobs=-1, random_state=42))])
    model.fit(train_df[features], train_df['is_canceled'])
    pred = model.predict(test_df[features])
    prob = model.predict_proba(test_df[features])[:, 1]
    y = test_df['is_canceled']
    metrics = {'Accuracy': accuracy_score(y, pred), 'Precision': precision_score(y, pred),
               'Recall': recall_score(y, pred), 'F1': f1_score(y, pred), 'ROC_AUC': roc_auc_score(y, prob)}
    return model, metrics

data = load_data()
model, live_metrics = load_model(tuple(info['features']))
if live_metrics is not None:
    info['metrics'] = live_metrics

months = ['January', 'February', 'March', 'April', 'May', 'June', 'July',
          'August', 'September', 'October', 'November', 'December']

with st.sidebar:
    st.header('🤖 Selected Model')
    st.success(f"{info['model_name']} (trained on {info['training_data']} data)")
    for k, v in info['metrics'].items():
        st.metric(k, f'{v:.3f}')
    if live_metrics is not None:
        st.caption('Deployed version: Random Forest with 150 trees, trained on the original training data; metrics are on the real 20% test set.')
    st.divider()
    hotel_filter = st.multiselect('Filter by Hotel', sorted(data['hotel'].unique()), default=sorted(data['hotel'].unique()))

st.title('🏨 Hotel Booking Cancellation Prediction System')
st.caption('Decision-support tool for hotel reservation managers')

tab1, tab2, tab3, tab4 = st.tabs(['📊 Dashboard', '🔮 Predict Cancellation', '📈 Model Performance', '💡 Recommendations'])

with tab1:
    d = data[data['hotel'].isin(hotel_filter)]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric('Total Bookings', f'{len(d):,}')
    c2.metric('Cancelled Bookings', f"{int(d['is_canceled'].sum()):,}")
    c3.metric('Cancellation Rate', f"{d['is_canceled'].mean() * 100:.1f}%")
    c4.metric('Average Daily Rate', f"{d['adr'].mean():.2f}")
    col1, col2 = st.columns(2)
    by_hotel = d.groupby('hotel')['is_canceled'].mean().reset_index()
    col1.plotly_chart(px.bar(by_hotel, x='hotel', y='is_canceled', color='hotel', title='Cancellation Rate by Hotel', labels={'is_canceled': 'Cancellation Rate'}))
    by_month = d.groupby('arrival_date_month')['is_canceled'].mean().reindex(months).reset_index()
    col2.plotly_chart(px.line(by_month, x='arrival_date_month', y='is_canceled', markers=True, title='Cancellation Rate by Arrival Month', labels={'is_canceled': 'Cancellation Rate', 'arrival_date_month': 'Month'}))
    col3, col4 = st.columns(2)
    by_dep = d.groupby('deposit_type')['is_canceled'].mean().reset_index()
    col3.plotly_chart(px.bar(by_dep, x='deposit_type', y='is_canceled', color='deposit_type', title='Cancellation Rate by Deposit Type', labels={'is_canceled': 'Cancellation Rate'}))
    by_seg = d.groupby('market_segment')['is_canceled'].mean().sort_values().reset_index()
    col4.plotly_chart(px.bar(by_seg, x='is_canceled', y='market_segment', orientation='h', title='Cancellation Rate by Market Segment', labels={'is_canceled': 'Cancellation Rate'}))
    col5, col6 = st.columns(2)
    d_plot = d.assign(Status=d['is_canceled'].map({0: 'Not Cancelled', 1: 'Cancelled'}))
    col5.plotly_chart(px.histogram(d_plot, x='lead_time', color='Status', nbins=50, barmode='overlay', title='Lead Time Distribution by Status'))
    status = d_plot['Status'].value_counts().reset_index()
    status.columns = ['Status', 'Count']
    col6.plotly_chart(px.pie(status, names='Status', values='Count', hole=0.45, title='Booking Status Share'))

with tab2:
    st.subheader('Enter Booking Characteristics')
    with st.form('predict_form'):
        a, b, c = st.columns(3)
        hotel = a.selectbox('Hotel', sorted(data['hotel'].unique()))
        lead_time = a.number_input('Lead Time (days)', 0, 800, 60)
        month = a.selectbox('Arrival Month', months)
        weekend = a.number_input('Weekend Nights', 0, 20, 1)
        week = a.number_input('Week Nights', 0, 50, 3)
        adults = a.number_input('Adults', 1, 4, 2)
        children = a.number_input('Children', 0, 3, 0)
        babies = a.number_input('Babies', 0, 2, 0)
        meal = b.selectbox('Meal Plan', sorted(data['meal'].unique()))
        country = b.selectbox('Country', sorted(data['country'].unique()))
        market = b.selectbox('Market Segment', sorted(data['market_segment'].unique()))
        channel = b.selectbox('Distribution Channel', sorted(data['distribution_channel'].unique()))
        room = b.selectbox('Reserved Room Type', sorted(data['reserved_room_type'].unique()))
        deposit = b.selectbox('Deposit Type', sorted(data['deposit_type'].unique()))
        customer = b.selectbox('Customer Type', sorted(data['customer_type'].unique()))
        agent = b.selectbox('Booked via Agent', ['Yes', 'No'])
        adr = c.number_input('Average Daily Rate', 0.0, 600.0, 100.0)
        repeated = c.selectbox('Repeated Guest', ['No', 'Yes'])
        prev_cancel = c.number_input('Previous Cancellations', 0, 30, 0)
        prev_ok = c.number_input('Previous Bookings Not Cancelled', 0, 80, 0)
        changes = c.number_input('Booking Changes', 0, 20, 0)
        waiting = c.number_input('Days in Waiting List', 0, 200, 0)
        parking = c.number_input('Car Parking Spaces', 0, 3, 0)
        special = c.number_input('Special Requests', 0, 5, 0)
        submitted = st.form_submit_button('Predict Cancellation', type='primary')
    if submitted:
        row = pd.DataFrame([{
            'hotel': hotel, 'lead_time': lead_time, 'arrival_date_month': month,
            'stays_in_weekend_nights': weekend, 'stays_in_week_nights': week,
            'adults': adults, 'children': children, 'babies': babies, 'meal': meal,
            'country': country, 'market_segment': market, 'distribution_channel': channel,
            'is_repeated_guest': 1 if repeated == 'Yes' else 0,
            'previous_cancellations': prev_cancel, 'previous_bookings_not_canceled': prev_ok,
            'reserved_room_type': room, 'booking_changes': changes, 'deposit_type': deposit,
            'has_agent': 1 if agent == 'Yes' else 0, 'days_in_waiting_list': waiting,
            'customer_type': customer, 'adr': adr, 'required_car_parking_spaces': parking,
            'total_of_special_requests': special, 'total_nights': weekend + week,
            'total_guests': adults + children + babies}])[info['features']]
        prob = float(model.predict_proba(row)[0][1])
        risk = 'High' if prob >= 0.7 else 'Medium' if prob >= 0.4 else 'Low'
        r1, r2, r3 = st.columns(3)
        r1.metric('Prediction', 'Cancelled' if prob >= 0.5 else 'Not Cancelled')
        r2.metric('Cancellation Probability', f'{prob:.1%}')
        r3.metric('Risk Level', risk)
        st.progress(prob)
        st.caption(f"Predicted by {info['model_name']} (ROC-AUC {info['metrics']['ROC_AUC']:.3f})")
        if risk == 'High':
            st.error('⚠️ High cancellation risk: request a non-refundable deposit, send reminder emails, and consider controlled overbooking for this date.')
        elif risk == 'Medium':
            st.warning('⚡ Moderate risk: send a pre-arrival confirmation, offer add-ons such as parking or meal upgrades, and monitor the booking.')
        else:
            st.success('✅ Low risk: booking is likely to be honoured. Focus on upselling and guest experience.')

with tab3:
    st.subheader('Model Comparison (tested on real hold-out data)')
    st.dataframe(pd.DataFrame(info['all_results']), hide_index=True)
    res = pd.DataFrame(info['all_results'])
    res['Setup'] = res['Model'] + ' | ' + res['Training_Data']
    melted = res.melt(id_vars='Setup', value_vars=['Accuracy', 'Precision', 'Recall', 'F1', 'ROC_AUC'], var_name='Metric', value_name='Score')
    st.plotly_chart(px.bar(melted, x='Metric', y='Score', color='Setup', barmode='group', title='Performance by Model and Training Source'))

with tab4:
    st.subheader('Business Recommendations for Reservation Managers')
    st.markdown('''
1. **Tighten deposit policy for long lead-time bookings**: bookings made far in advance cancel much more often; use partial non-refundable deposits beyond 90 days.
2. **Watch Online TA and Group segments**: these segments have the highest cancellation rates; apply stricter cancellation windows and track pickup closely.
3. **Use risk-based overbooking**: overbook by the expected number of cancellations from the model's probabilities, not by a flat percentage.
4. **Engage guests before arrival**: automated reminders, pre-check-in and add-on offers 7–14 days before arrival lower no-shows for medium-risk bookings.
5. **Reward commitment**: guests with special requests, parking needs or a history of repeat stays rarely cancel; prioritise them with loyalty perks.
6. **Plan for seasonal peaks**: cancellation peaks in summer months; adjust inventory release and rate fences for those dates.
7. **Retrain the model regularly**: refresh it every quarter with new booking data; synthetic data can supplement scarce segments but should not replace real data.
''')
