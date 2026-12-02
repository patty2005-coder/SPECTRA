import unittest
from app import app
from core import MODEL

class AppTests(unittest.TestCase):
    def setUp(self): self.client = app.test_client()
    def test_pages(self):
        for path in ['/', '/dashboard','/predict-page','/api/health','/api/summary']:
            self.assertEqual(self.client.get(path).status_code,200)
    def test_invalid(self):
        self.assertEqual(self.client.post('/api/predict',json=dict(attendance_percentage=101,previous_gpa=7.5,study_hours_per_day=3)).status_code,400)
    @unittest.skipUnless(MODEL.exists(),'Train model first')
    def test_prediction(self):
        r=self.client.post('/api/predict',json=dict(attendance_percentage=85,previous_gpa=7.5,study_hours_per_day=3))
        self.assertEqual(r.status_code,200)
        self.assertIsInstance(r.json['predicted_score'],float)
