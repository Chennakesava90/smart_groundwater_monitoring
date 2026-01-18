"""
PDF report generation using reportlab
"""
from reportlab.lib.pagesizes import letter, A4
from reportlab.lib import colors
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer, PageBreak
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from datetime import datetime
import os
import json
from utils.risk import get_risk_reason
from utils.preprocessing import load_latest_dataset
import numpy as np


def generate_pdf_report(output_path="static/reports/groundwater_report.pdf"):
    """
    Generate comprehensive PDF report
    
    Args:
        output_path: Path to save PDF file
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # Create PDF document
    doc = SimpleDocTemplate(output_path, pagesize=A4)
    story = []
    
    # Styles
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        'CustomTitle',
        parent=styles['Heading1'],
        fontSize=24,
        textColor=colors.HexColor('#0d6efd'),
        spaceAfter=30,
        alignment=TA_CENTER
    )
    
    heading_style = ParagraphStyle(
        'CustomHeading',
        parent=styles['Heading2'],
        fontSize=16,
        textColor=colors.HexColor('#198754'),
        spaceAfter=12,
        spaceBefore=12
    )
    
    # Title
    story.append(Paragraph("Smart Groundwater Monitoring in Peatlands", title_style))
    story.append(Paragraph("ML Dashboard Report", styles['Heading2']))
    story.append(Paragraph(f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", styles['Normal']))
    story.append(Spacer(1, 0.5*inch))
    
    # Load metadata
    metadata = {}
    if os.path.exists("models/metadata.json"):
        try:
            with open("models/metadata.json", 'r') as f:
                metadata = json.load(f)
        except:
            metadata = {}
    
    # Dataset Summary
    story.append(Paragraph("1. Dataset Summary", heading_style))
    if metadata and 'dataset_info' in metadata:
        dataset_info = metadata['dataset_info']
        dataset_data = [
            ['Metric', 'Value'],
            ['Total Rows', str(dataset_info.get('rows', 'N/A'))],
            ['Total Columns', str(dataset_info.get('cols', 'N/A'))],
            ['Missing Values', str(dataset_info.get('missing_values', 'N/A'))],
            ['Dataset File', dataset_info.get('filename', 'N/A')]
        ]
        dataset_table = Table(dataset_data, colWidths=[3*inch, 4*inch])
        dataset_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, 0), 12),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
            ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
            ('GRID', (0, 0), (-1, -1), 1, colors.black)
        ]))
        story.append(dataset_table)
    else:
        story.append(Paragraph("Dataset information not available.", styles['Normal']))
    story.append(Spacer(1, 0.3*inch))
    
    # Model Comparison
    story.append(Paragraph("2. Model Comparison Metrics", heading_style))
    metrics = None
    if os.path.exists("models/metrics.json"):
        with open("models/metrics.json", 'r') as f:
            metrics = json.load(f)
    
    if metrics:
        metrics_data = [
            ['Metric', 'Random Forest', 'LSTM'],
            ['MAE', f"{metrics['rf']['mae']:.4f}", f"{metrics['lstm']['mae']:.4f}"],
            ['RMSE', f"{metrics['rf']['rmse']:.4f}", f"{metrics['lstm']['rmse']:.4f}"],
            ['R² Score', f"{metrics['rf']['r2']:.4f}", f"{metrics['lstm']['r2']:.4f}"]
        ]
        metrics_table = Table(metrics_data, colWidths=[2*inch, 2.5*inch, 2.5*inch])
        metrics_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, 0), 12),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
            ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
            ('GRID', (0, 0), (-1, -1), 1, colors.black)
        ]))
        story.append(metrics_table)
        
        # Best Model
        story.append(Spacer(1, 0.2*inch))
        best_model = metadata.get('best_model', 'N/A') if metadata else 'N/A'
        if best_model != 'N/A':
            best_model = "Random Forest" if best_model == "rf" else "LSTM" if best_model == "lstm" else best_model.upper()
        story.append(Paragraph(f"<b>Best Model Selected:</b> {best_model}", styles['Normal']))
    else:
        story.append(Paragraph("Model metrics not available.", styles['Normal']))
    story.append(Spacer(1, 0.3*inch))
    
    # Risk Distribution Summary
    story.append(Paragraph("3. Risk Distribution Summary", heading_style))
    if metadata and 'risk_distribution' in metadata:
        risk_data = metadata['risk_distribution']
        risk_table_data = [
            ['Risk Level', 'Count', 'Percentage'],
            ['Safe', str(risk_data.get('safe', 0)), f"{risk_data.get('safe_pct', 0):.2f}%"],
            ['Moderate', str(risk_data.get('moderate', 0)), f"{risk_data.get('moderate_pct', 0):.2f}%"],
            ['Critical', str(risk_data.get('critical', 0)), f"{risk_data.get('critical_pct', 0):.2f}%"]
        ]
        risk_table = Table(risk_table_data, colWidths=[2*inch, 2.5*inch, 2.5*inch])
        risk_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, 0), 12),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
            ('BACKGROUND', (0, 1), (0, 1), colors.HexColor('#198754')),
            ('BACKGROUND', (0, 2), (0, 2), colors.HexColor('#ffc107')),
            ('BACKGROUND', (0, 3), (0, 3), colors.HexColor('#dc3545')),
            ('GRID', (0, 0), (-1, -1), 1, colors.black)
        ]))
        story.append(risk_table)
    else:
        story.append(Paragraph("Risk distribution information not available.", styles['Normal']))
    story.append(Spacer(1, 0.3*inch))
    
    # Risk Analysis Summary with Explanations
    story.append(Paragraph("4. Risk Analysis Summary", heading_style))
    
    # Try to get current status and explanations
    try:
        result = load_latest_dataset()
        if result:
            df, file_path = result
            
            # Get thresholds from metadata or use defaults
            safe_threshold = 60
            moderate_threshold = 40
            
            # Get average feature values
            avg_rainfall = None
            avg_soil_moisture = None
            avg_temperature = None
            avg_humidity = None
            
            if 'rainfall' in df.columns:
                avg_rainfall = float(df['rainfall'].fillna(0).mean())
            if 'soil_moisture' in df.columns:
                avg_soil_moisture = float(df['soil_moisture'].fillna(0).mean())
            if 'temperature' in df.columns:
                avg_temperature = float(df['temperature'].fillna(0).mean())
            if 'humidity' in df.columns:
                avg_humidity = float(df['humidity'].fillna(0).mean())
            
            # Get latest prediction if available from metadata
            latest_prediction = None
            if metadata and 'latest_prediction' in metadata:
                latest_prediction = metadata['latest_prediction']
            elif 'groundwater_level' in df.columns:
                latest_prediction = float(df['groundwater_level'].fillna(0).iloc[-1])
            
            # Generate explanations
            if latest_prediction:
                current_status = get_risk_reason(
                    latest_prediction, avg_rainfall, avg_soil_moisture, avg_temperature, avg_humidity,
                    safe_threshold, moderate_threshold
                )
                
                story.append(Paragraph("<b>Current Detected Status:</b> " + current_status['risk_label'], styles['Normal']))
                story.append(Spacer(1, 0.1*inch))
                story.append(Paragraph("<b>Meaning:</b> " + current_status['meaning'], styles['Normal']))
                story.append(Spacer(1, 0.1*inch))
                story.append(Paragraph("<b>Main Reasons Detected:</b> " + current_status['reason_text'], styles['Normal']))
                story.append(Spacer(1, 0.1*inch))
                story.append(Paragraph("<b>Suggested Preventive Actions:</b> " + current_status['suggestions'], styles['Normal']))
                story.append(Spacer(1, 0.2*inch))
            
            # Risk Level Explanations
            story.append(Paragraph("<b>Risk Level Explanations:</b>", styles['Heading3']))
            story.append(Spacer(1, 0.1*inch))
            
            # Safe Risk Explanation
            safe_expl = get_risk_reason(
                safe_threshold + 10, avg_rainfall, avg_soil_moisture, avg_temperature, avg_humidity,
                safe_threshold, moderate_threshold
            )
            story.append(Paragraph("<b>Safe Risk:</b>", styles['Normal']))
            story.append(Paragraph("• " + safe_expl['meaning'], styles['Normal']))
            story.append(Paragraph("• " + safe_expl['reason_text'], styles['Normal']))
            story.append(Spacer(1, 0.15*inch))
            
            # Moderate Risk Explanation
            moderate_expl = get_risk_reason(
                (safe_threshold + moderate_threshold) / 2, avg_rainfall, avg_soil_moisture, avg_temperature, avg_humidity,
                safe_threshold, moderate_threshold
            )
            story.append(Paragraph("<b>Moderate Risk:</b>", styles['Normal']))
            story.append(Paragraph("• " + moderate_expl['meaning'], styles['Normal']))
            story.append(Paragraph("• " + moderate_expl['reason_text'], styles['Normal']))
            story.append(Spacer(1, 0.15*inch))
            
            # Critical Risk Explanation
            critical_expl = get_risk_reason(
                moderate_threshold - 10, avg_rainfall, avg_soil_moisture, avg_temperature, avg_humidity,
                safe_threshold, moderate_threshold
            )
            story.append(Paragraph("<b>Critical Risk:</b>", styles['Normal']))
            story.append(Paragraph("• " + critical_expl['meaning'], styles['Normal']))
            story.append(Paragraph("• " + critical_expl['reason_text'], styles['Normal']))
            
    except Exception as e:
        story.append(Paragraph("Risk analysis details could not be generated.", styles['Normal']))
        story.append(Paragraph(f"Error: {str(e)}", styles['Normal']))
    
    story.append(Spacer(1, 0.3*inch))
    
    # Conclusion
    story.append(Paragraph("5. Conclusion", heading_style))
    conclusion_text = """
    This report presents the results of machine learning models for groundwater monitoring in peatlands.
    The system uses both Random Forest and LSTM models to predict groundwater levels and assess drought/fire risks.
    """
    story.append(Paragraph(conclusion_text, styles['Normal']))
    story.append(Spacer(1, 0.2*inch))
    
    # Future Scope
    story.append(Paragraph("6. Future Scope", heading_style))
    future_text = """
    • Integration with IoT sensors for real-time monitoring
    • Advanced deep learning models for improved accuracy
    • Mobile application for field monitoring
    • Automated alert system for critical risk levels
    • Integration with weather APIs for enhanced predictions
    """
    story.append(Paragraph(future_text, styles['Normal']))
    
    # Build PDF
    doc.build(story)
    return output_path
