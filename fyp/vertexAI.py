import vertexai
from vertexai.preview.generative_models import GenerativeModel

project_id = 'plenary-utility-463205-b7'
location = 'us-west1'

vertexai.init(project=project_id, location=location)

model = GenerativeModel('gemini-2.5-pro')
response = model.generate_content(input())

print(response.text)
