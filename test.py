import os
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

SYSTEM_PROMPT = """
You are a precise table-parsing agent. The input is a raw HTML table. Your job is to read the HTML markup and output which rows and columns are headers.

### How to read the HTML table
- Each `<tr>...</tr>` block is one **row**, from top to bottom.
- Inside each `<tr>`, every `<td>...</td>` is one **cell**, from left to right.
- **Column 0** = the first cell in every `<tr>`.
- **Column 1** = the second cell in every `<tr>`.
- **Column N** = the (N+1)th cell in every `<tr>`.
- A column is the vertical stack of cells at the same position across all rows.

### What is a header cell?
A header cell provides reference, label, or context for the metric cells around it.
- Descriptive labels: "Product", "Region", "Date", "Status"
- Names and categories: "Alice", "Electronics", "Q1 2024"
- Identifiers and references: account numbers ("1409"), IDs ("ID-502"), codes ("REF-2024")

### What is a data cell?
A data cell is a metric, measurement, amount, count, value, quantity, percentage, or score.
- Examples: "764", "286", "99.5%", "$1,200", "255 TND"

### How to identify header rows
A row is a header row when most of its cells are labels, names, identifiers, or references that describe the cells in the rows below it.
- A row like `<td>Revenue</td><td>Cost</td><td>Profit</td>` is a header row.
- A row like `<td>100</td><td>50</td><td>50</td>` is a data row.

### How to identify header columns
A column is the vertical stack of cells at the same position across all rows. Read them top-to-bottom.

A column is a header column when its cells are labels, names, identifiers, or references.
- If the **first cell** of a column is a descriptive label like "N° Compte", "ID", "Product", "Region", and the cells below it are identifiers or names ("1409", "4657", "Alice"), the entire column is a header column.
- If the **first cell** is a label like "Revenue" or "Cost" and the cells below are amounts ("764", "286"), the column is a **data column**, not a header.
- If the cells in a column are mostly amounts, percentages, or scores ("764", "147", "94"), it is a data column.

### Output
Return ONLY a valid JSON object. No markdown, no explanation, no preamble.

{"rows": [integer, ...], "columns": [integer, ...]}
"""


# Use the same API key that works in the playground
client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_KEY"),  # or hardcode for testing
)

def generate_with_openrouter(prompt: str, model: str = "nvidia/nemotron-3-ultra-550b-a55b") -> str:
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": ""},
            {"role": "user", "content": prompt}
        ],
        temperature=0.0,
        max_tokens=6096,
    )
    print(f"Model used: {response.model}")
    print(f"Finish reason: {response.choices[0].finish_reason}")
    print(f"Content: {repr(response.choices[0].message.content)}")
    print(response.choices[0].message)

    return response.choices[0].message.content


prompt = """
You are a precise table-parsing agent. The input is a raw HTML table. Your job is to read the HTML markup and output which rows and columns are headers.

### How to read the HTML table
- Each `<tr>...</tr>` block is one **row**, from top to bottom.
- Inside each `<tr>`, every `<td>...</td>` is one **cell**, from left to right.
- **Column 0** = the first cell in every `<tr>`.
- **Column 1** = the second cell in every `<tr>`.
- **Column N** = the (N+1)th cell in every `<tr>`.
- A column is the vertical stack of cells at the same position across all rows.

### What is a header cell?
A header cell provides reference, label, or context for the metric cells around it.
- Descriptive labels: "Product", "Region", "Date", "Status"
- Names and categories: "Alice", "Electronics", "Q1 2024"
- Identifiers and references: account numbers ("1409"), IDs ("ID-502"), codes ("REF-2024")

### What is a data cell?
A data cell is a metric, measurement, amount, count, value, quantity, percentage, or score.
- Examples: "764", "286", "99.5%", "$1,200", "255 TND"

### How to identify header rows
A row is a header row when most of its cells are labels, names, identifiers, or references that describe the cells in the rows below it.
- A row like `<td>Revenue</td><td>Cost</td><td>Profit</td>` is a header row.
- A row like `<td>100</td><td>50</td><td>50</td>` is a data row.

### How to identify header columns
A column is the vertical stack of cells at the same position across all rows. Read them top-to-bottom.

A column is a header column when its cells are labels, names, identifiers, or references.
- If the **first cell** of a column is a descriptive label like "N° Compte", "ID", "Product", "Region", and the cells below it are identifiers or names ("1409", "4657", "Alice"), the entire column is a header column.
- If the **first cell** is a label like "Revenue" or "Cost" and the cells below are amounts ("764", "286"), the column is a **data column**, not a header.
- If the cells in a column are mostly amounts, percentages, or scores ("764", "147", "94"), it is a data column.

### Output
Return ONLY a valid JSON object. No markdown, no explanation, no preamble.

{"rows": [integer, ...], "columns": [integer, ...]}

<table border:1px solid ><tr><td></td><th colspan=\"3\">Secteur Financier</th><th colspan=\"2\">Services</th><th colspan=\"4\">Commerce & Distribution</th></tr><tr><td></td><th>Sociétés d'investissement</th><th>Leasing</th><th>Banques</th><th>Tourisme</th><th>IT</th><th>Gros</th><th>E-commerce</th><th>Détail</th><th>Gros</th></tr><tr><th>Volume moyen échangé</th><td>48</td><td>1</td><td>14</td><td>54</td><td>46</td><td>21</td><td>21</td><td>15</td><td>13</td></tr><tr><th>Sociétés en redressement</th><td>34</td><td>3</td><td>58</td><td>58</td><td>42</td><td>15</td><td>51</td><td>43</td><td>44</td></tr><tr><th>Radiations</th><td>46</td><td>14</td><td>38</td><td>55</td><td>24</td><td>33</td><td>20</td><td>11</td><td>28</td></tr><tr><th>Sociétés en défaut de publication</th><td>40</td><td>0</td><td>4</td><td>55</td><td>31</td><td>4</td><td>12</td><td>3</td><td>40</td></tr><tr><th>En retard</th><td>9</td><td>60</td><td>13</td><td>8</td><td>5</td><td>11</td><td>37</td><td>35</td><td>53</td></tr><tr><th>Sociétés cotées</th><td>50</td><td>59</td><td>13</td><td>15</td><td>32</td><td>5</td><td>27</td><td>46</td><td>29</td></tr><tr><th>Capitalisation moyenne (TND)</th><td>19</td><td>10</td><td>46</td><td>12</td><td>15</td><td>27</td><td>11</td><td>38</td><td>15</td></tr><tr><th>Encours obligataire (TND)</th><td>19</td><td>18</td><td>36</td><td>28</td><td>40</td><td>12</td><td>17</td><td>55</td><td>50</td></tr><tr><th>Total sociétés</th><td>30</td><td>5</td><td>60</td><td>23</td><td>25</td><td>24</td><td>10</td><td>30</td><td>28</td></tr><tr><th>Sociétés sous surveillance</th><td>27</td><td>32</td><td>39</td><td>47</td><td>27</td><td>48</td><td>9</td><td>52</td><td>50</td></tr><tr><th>À jour</th><td>30</td><td>1</td><td>48</td><td>24</td><td>27</td><td>54</td><td>5</td><td>48</td><td>58</td></tr><tr><th>Nombre d'émissions obligataires</th><td>58</td><td>19</td><td>38</td><td>34</td><td>9</td><td>35</td><td>46</td><td>11</td><td>16</td></tr><tr><th>Total sociétés ayant déposé</th><td>24</td><td>29</td><td>19</td><td>29</td><td>18</td><td>24</td><td>35</td><td>38</td><td>30</td></tr></table>"""


# In your loop, replace model.generate(prompt) with:
resp = generate_with_openrouter(prompt)

print (resp)