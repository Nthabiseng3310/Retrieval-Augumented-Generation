# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC

# COMMAND ----------

# MAGIC %md
# MAGIC ##Creating a MultiChoice TV Guide Bot to ask and get answers regarding the Channels it provides in Natural language
# MAGIC

# COMMAND ----------

# DBTITLE 1,Install the required libraries
# MAGIC
# MAGIC %pip install -U transformers
# MAGIC %pip install -U sentence-transformers
# MAGIC %pip install -U langchain
# MAGIC %pip install -U langchain-community
# MAGIC %pip install -U langchain-text-splitters
# MAGIC %pip install -U langchain-huggingface
# MAGIC %pip install -U faiss-cpu
# MAGIC %pip install -U databricks-langchain
# MAGIC

# COMMAND ----------

# DBTITLE 1,Import the libraries

import pandas as pd
import csv
import re

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from databricks_langchain import ChatDatabricks


# COMMAND ----------

# DBTITLE 1,Upload  TV Guide file to Databricks

file_path = "/Volumes/main/default/tv_guide/MULTICHOICE TV GUIDE.csv"


# COMMAND ----------

# DBTITLE 1,Data_Cleaning

# TV Guide CSV lives in the multichoice catalog volume (main/default does not exist)
file_path = "/Volumes/multichoice/tv_guide/multichoice/MULTICHOICE TV GUIDE.csv"

# Read the file line by line
with open(file_path, "r", encoding="utf-8-sig") as file:
    lines = file.readlines()

# Create the correct column names
columns = lines[0].strip().split(";")[:21]
columns.append("channel_genre")

clean_rows = []
skipped_rows = 0

# Clean each data row
for line in lines[1:]:

    line = line.strip()

    # Format 1: rows wrapped in quotation marks
    if line.startswith('"'):

        line = line[1:]

        # Remove extra semicolons at the end
        line = re.sub(r";+$", "", line)

        # Remove the final outer quotation mark
        if line.endswith('"'):
            line = line[:-1]

        # Fix quotation marks inside the row
        line = line.replace('""', '"')

        # Read comma-separated data
        row = next(csv.reader([line], delimiter=","))

    # Format 2: semicolon-separated rows
    else:

        line = line.rstrip(";")

        row = next(csv.reader([line], delimiter=";"))

    # Keep rows with the expected 22 columns
    if len(row) == 22:

        # Remove extra semicolons from the genre
        row[-1] = row[-1].rstrip(";")

        clean_rows.append(row)

    else:
        skipped_rows += 1

# Create the cleaned DataFrame
tv_df = pd.DataFrame(clean_rows, columns=columns)

print("Cleaned rows:", len(tv_df))
print("Skipped rows:", skipped_rows)

display(tv_df.head())


# COMMAND ----------

# DBTITLE 1,cleaned data:

print(tv_df.shape)
print(tv_df.columns.tolist())
print(tv_df.isnull().sum())


# COMMAND ----------

# DBTITLE 1,Prepare the text for RAG

# Replace text such as "null" with missing values
tv_df = tv_df.replace(["null", "None", ""], pd.NA)

# Convert programme date and time
tv_df["event_date"] = pd.to_datetime(
    tv_df["event_date"],
    errors="coerce"
)

# Convert duration to a number
tv_df["duration"] = pd.to_numeric(
    tv_df["duration"],
    errors="coerce"
)

# Remove rows without a programme title or date
tv_df = tv_df.dropna(
    subset=["event_date", "EPG_Title"]
)

print(tv_df.shape)


# COMMAND ----------

# DBTITLE 1,text document for each programme:

documents = []

for _, row in tv_df.iterrows():

    text = f"""
    Programme: {row['EPG_Title']}
    Channel: {row['short_name']}
    Channel Number: {row['channel_number']}
    Date and Time: {row['event_date']}
    Duration: {row['duration']} minutes
    Genre: {row['channel_genre']}
    Rating: {row['rating']}
    Description: {row['EPG_ShortSynopsis']}
    Details: {row['EPG_LongSynopsis']}
    """

    documents.append(
        Document(
            page_content=text,
            metadata={
                "channel": str(row["short_name"]),
                "programme": str(row["EPG_Title"]),
                "date": str(row["event_date"])
            }
        )
    )

print("Documents created:", len(documents))


# COMMAND ----------

# MAGIC %md
# MAGIC #A Document contains two things:
# MAGIC - page_content — the text the AI will search.
# MAGIC - metadata — extra information such as channel, programme and date.

# COMMAND ----------

# DBTITLE 1,Chunking
#Chunking means breaking long text into smaller pieces so the search system can find the relevant information more easily.

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500, #each chunk is about 500 characters.
    chunk_overlap=80 #neighbouring chunks share 80 characters.
)

chunks = text_splitter.split_documents(documents)

print("Number of chunks:", len(chunks))


# COMMAND ----------

# DBTITLE 1,Embeddings
#Embeddings turn text into numbers that represent its meaning.
#We will use a small Hugging Face embedding model called all-MiniLM-L6-v2.

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


# COMMAND ----------

# DBTITLE 1,FAISS
#FAISS will store the embeddings and help us search for similar programme information.FAISS (Facebook AI Similarity Search) is a fast vector search library that finds the most relevant document chunks for a Retrieval-Augmented Generation (RAG) pipeline before an LLM generates an answer.


#1,000 documents for testing
test_chunks = text_splitter.split_documents(
    documents[:1000]
)

# Create the vector database
vector_db = FAISS.from_documents(
    test_chunks,
    embeddings
)

print("Vector database created!")


# COMMAND ----------

# DBTITLE 1,Testing the search
#testing whether the retriever can find relevant programmes.

question = "Which programmes are about cooking?"

results = vector_db.similarity_search(
    question,
    k=4
)

for result in results:

    print(result.page_content)
    print("--------------------")


# COMMAND ----------

# DBTITLE 1,Connecting the LLM

llm = ChatDatabricks(
    endpoint="databricks-meta-llama-3-3-70b-instruct",
    temperature=0.1,
    max_tokens=500
)


# COMMAND ----------

# DBTITLE 1,Create the RAG prompt

#The prompt tells the AI how to use the retrieved TV Guide information.This is important because we want the bot to answer from the TV Guide, not guess.
prompt = ChatPromptTemplate.from_template("""
You are a helpful TV Guide assistant.

Answer the user's question using only the
TV Guide information provided below.

If the answer is not in the information,
say: "I could not find that in the TV Guide."

Do not invent programme times or channels.

TV Guide information:
{context}

User question:
{question}

Answer clearly and simply.
""")


# COMMAND ----------

# DBTITLE 1,Build the chatbot

def tv_guide_bot(question):

    # Search for relevant TV Guide information
    results = vector_db.similarity_search(
        question,
        k=4
    )

    # Combine the search results
    context = "\n\n".join(
        [result.page_content for result in results]
    )

    # Create the prompt
    messages = prompt.format_messages(
        context=context,
        question=question
    )

    # Ask the AI model
    answer = llm.invoke(messages)

    return answer.content


# COMMAND ----------

# MAGIC %md
# MAGIC #This will:
# MAGIC 1. Receive the user's question.
# MAGIC 2. Search the vector database.
# MAGIC 3. Collect the relevant TV Guide information.
# MAGIC 4. Send the information and question to the LLM.
# MAGIC 5. Return the answer.

# COMMAND ----------

# DBTITLE 1,ASK TV_GUIDEBOT

question = "What programmes are showing on M-Net?"

answer = tv_guide_bot(question)

print(answer)


# COMMAND ----------

# DBTITLE 1,2nd Question

print(
    tv_guide_bot(
        "What is the description of MasterChef Australia?"
    )
)


# COMMAND ----------

# DBTITLE 1,Saving cleaened TVg

# Prepare the cleaned data for Spark
tv_df_for_spark = tv_df.copy()

# Convert the date to text for this simple example
tv_df_for_spark["event_date"] = (
    tv_df_for_spark["event_date"].astype(str)
)

# Replace missing values with None
tv_df_for_spark = tv_df_for_spark.astype(object)
tv_df_for_spark = tv_df_for_spark.where(
    pd.notna(tv_df_for_spark), None
)

# Convert pandas DataFrame to Spark DataFrame
tv_spark_df = spark.createDataFrame(
    tv_df_for_spark
)

# Save as a Delta table
tv_spark_df.write \
    .format("delta") \
    .mode("overwrite") \
    .saveAsTable("multichoice.tv_guide.tv_guide_clean")


# COMMAND ----------

# DBTITLE 1,gradio for Visuals

import gradio as gr

def answer_question(question):
    return tv_guide_bot(question)

demo = gr.Interface(
    fn=answer_question,
    inputs=gr.Textbox(
        label="Ask about the TV Guide"
    ),
    outputs=gr.Textbox(
        label="Answer"
    ),
    title="MultiChoice TV Guide Bot"
)

demo.launch()

# COMMAND ----------

# DBTITLE 1,Interactive chat UI
# Interactive chat UI — type a question and press the button
import ipywidgets as widgets
from IPython.display import display, clear_output

question_box = widgets.Text(
    placeholder="e.g. What cartoons can I watch tonight?",
    description="Ask:",
    layout=widgets.Layout(width="100%"),
)
ask_button = widgets.Button(description="Ask the bot", button_style="primary")
answer_area = widgets.Output()

def on_ask(_):
    with answer_area:
        clear_output()
        q = question_box.value.strip()
        if not q:
            print("Type a question first, then press 'Ask the bot'.")
            return
        print("Thinking...\n")
        answer = tv_guide_bot(q)
        print(answer)

ask_button.on_click(on_ask)
display(widgets.VBox([question_box, ask_button, answer_area]))