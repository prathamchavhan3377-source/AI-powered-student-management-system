# app.py

# --- FLASK AND DATABASE SETUP ---
import csv       # Necessary for reading and parsing CSV file content
from io import StringIO # Helps handle the file data submitted via the web form
from flask import Flask, render_template, request, redirect, url_for
from flask_sqlalchemy import SQLAlchemy
from sqlalchemy.exc import IntegrityError # Handles duplicate Roll Number errors

# --- AI/ML LIBRARIES ---
import pandas as pd
from sklearn.linear_model import LinearRegression
import numpy as np

# 1. Initialize the Flask application
app = Flask(__name__)

# --- DATABASE CONFIGURATION (SQLite) ---
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///students.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
db = SQLAlchemy(app)

# -----------------------------------------------------------------

## 🗃️ DATABASE MODELS (Schema)

class Student(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(100), nullable=False)
    roll_number = db.Column(db.String(20), unique=True, nullable=False) # UNIQUE constraint
    department = db.Column(db.String(50))
    performance_records = db.relationship('Performance', backref='student', lazy=True)

class Performance(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    subject = db.Column(db.String(50), nullable=False)
    marks = db.Column(db.Integer, nullable=False) 
    attendance = db.Column(db.Integer) 
    student_id = db.Column(db.Integer, db.ForeignKey('student.id'), nullable=False)

# -----------------------------------------------------------------

## 🧠 AI Integration: Performance Prediction Model

TRAINING_DATA = {
    'prev_marks': [60, 75, 80, 95, 50, 70, 85, 45, 65, 90],
    'attendance': [70, 85, 90, 98, 65, 80, 92, 60, 78, 95],
    'predicted_future_marks': [65, 78, 85, 96, 55, 75, 88, 50, 70, 92]
}

def train_performance_predictor():
    """Trains a simple linear regression model."""
    df = pd.DataFrame(TRAINING_DATA)
    X = df[['prev_marks', 'attendance']]
    y = df['predicted_future_marks']
    model = LinearRegression()
    model.fit(X, y)
    return model

performance_model = train_performance_predictor()

def predict_score(prev_marks, attendance):
    """Uses the trained model to predict a score."""
    if prev_marks == 0 and attendance == 0:
        return "N/A (No Data)"
        
    new_data = np.array([[prev_marks, attendance]])
    prediction = performance_model.predict(new_data)
    return max(0, min(100, round(prediction[0], 2)))

# -----------------------------------------------------------------

## 🌐 ROUTE HANDLERS (Views)

@app.route('/', methods=['GET', 'POST'])
def add_student():
    """Handles adding a new student, with rollback and error display on duplicate roll numbers."""
    error = None 
    
    if request.method == 'POST':
        name = request.form.get('name')
        roll_number = request.form.get('roll_number')
        department = request.form.get('department')
        
        new_student = Student(name=name, roll_number=roll_number, department=department)
        
        try:
            db.session.add(new_student)
            db.session.commit()
            return redirect(url_for('list_students'))
            
        except IntegrityError:
            db.session.rollback()
            error = f"Error: Roll Number '{roll_number}' already exists. Please use a unique Roll Number."
        
        except Exception as e:
            db.session.rollback()
            error = f"An unexpected error occurred: {e}"

    return render_template('add_student.html', error=error) 


@app.route('/students')
def list_students():
    """Displays student dashboard, calculating averages and showing AI predictions."""
    students = Student.query.all()
    
    students_data = []
    for student in students:
        if student.performance_records:
            marks_list = [p.marks for p in student.performance_records]
            attendance_list = [p.attendance for p in student.performance_records]
            
            avg_marks = np.mean(marks_list)
            avg_attendance = np.mean(attendance_list)
        else:
            avg_marks = 0
            avg_attendance = 0
        
        predicted_score = predict_score(avg_marks, avg_attendance)

        students_data.append({
            'id': student.id,
            'name': student.name,
            'roll_number': student.roll_number,
            'avg_marks': round(avg_marks, 2),
            'avg_attendance': round(avg_attendance, 2),
            'prediction': predicted_score 
        })

    return render_template('list_students.html', students=students_data)


@app.route('/add_performance/<int:student_id>', methods=['GET', 'POST'])
def add_performance(student_id):
    """Handles data input for marks and attendance for a specific student."""
    student = Student.query.get_or_404(student_id)
    error = None

    if request.method == 'POST':
        try:
            subject = request.form.get('subject')
            marks = int(request.form.get('marks'))       
            attendance = int(request.form.get('attendance')) 
            
            if not 0 <= marks <= 100 or not 0 <= attendance <= 100:
                 raise ValueError("Marks and Attendance must be between 0 and 100.")

            new_performance = Performance(
                subject=subject, 
                marks=marks, 
                attendance=attendance, 
                student_id=student.id
            )
            db.session.add(new_performance)
            db.session.commit()
            
            return redirect(url_for('list_students'))
        except ValueError as e:
            error = str(e) or "Marks and Attendance must be valid numbers (0-100)."
        except Exception:
             error = "An unknown error occurred while saving to the database."
        
    return render_template('add_performance.html', student=student, error=error)


# 4. Main execution block
if __name__ == '__main__':
    with app.app_context():
        db.create_all()
    app.run(debug=True)