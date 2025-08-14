import json
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.exceptions import OutputParserException
from llm_helper import llm

def process_post(raw_file_path, processed_file_path):
    enriched_posts = []
    with open(raw_file_path, encoding='utf-8') as file:
        posts = json.load(file) # post = {'text':'abc','engagement':345}
        for post in posts:
            metadata = extract_metadata(post['text'])# metadata = {'line_count': 10,'language': 'English','tags': ['Mental health','Motivation']}
            post_with_metadata = post | metadata
            enriched_posts.append(post_with_metadata)


    unified_tags = get_unified_tags(enriched_posts)
    
    for post in enriched_posts:
        current_tags = post['tags']   
        new_tags = set()
        for tag in current_tags:
            try:
                new_tags.add(unified_tags[tag])
            except KeyError:
                # If a key isn't found, keep the original tag
                new_tags.add(tag)
        post['tags'] = list(new_tags)
    
    
    with open(processed_file_path, encoding='utf-8', mode="w") as outfile:
        json.dump(enriched_posts, outfile, indent=4)
        
def get_unified_tags(posts_with_metadata):
    unique_tags = set()
    for post in posts_with_metadata:
        unique_tags.update(post['tags'])
        
    unique_tags_list = ', '.join(unique_tags)
    
    template = '''
    I willgive you a list of tags. You need to unify tags with the following requirments,
    1. Tags are unified and merged to create a shorter list.
        Example 1: "leadership","true leadership","ownership","enterpreneurship" can be all merged into a single tag "Leadership".
        Example 2: "teams","connection","unity","teamwork" can be mapped to "Team Work".
        Example 3: "nurturing growth","removing obstacles","responsibility","accountability","productivity","innovation", "creativity", "empower the narrative" can be mapped to "Self Improvement".
        Example 4: "success","focus","goals"," purpose","motivation","trust","strength","belive in yourself" can be mapped to "Motivation".
    2. Each tag should be follow title case convention. example: "Leadership","Self Improvement","Motivation","Team Work"
    3. output should be a JSON object, No preamble 
    4. Output should have mapping of original tag and the unified tag.
    For Example: {{"ownership": "Leadership", "connection":"Team Work", "success":"Motivation", "creativity":"Self Improvement"}}
    
    Here is a list of tags:
    {go_tags}
    '''    

    pt = PromptTemplate.from_template(template)
    chain = pt | llm
    response = chain.invoke(input={'go_tags':str(unique_tags_list)})
    
    try:
        json_parser = JsonOutputParser()
        tag_res = json_parser.parse(response.content)
    except OutputParserException:
        raise OutputParserException("Context too big. Unable to parse jobs!")
    return tag_res
    
def extract_metadata(post):
    template = '''
    You are given a LinkedIn post. You need to extract the nnumber of lines, language of the post and tags.
    1. Return a valid JSON. No preamble.
    2. JSON object should have eaxctly three keys: line_count, language and tags.
    3. tags is an array of text tags. Extract maximum three tags.
    4. Language should be English or Hinglish (Hinglish means Hindi + English)
    
    Here is the actual post on which you need to perform this task:
    {go_post}
    '''
    pt = PromptTemplate.from_template(template)
    chain = pt | llm
    response = chain.invoke(input={'go_post':post})
    
    try:
        json_parser = JsonOutputParser()
        res = json_parser.parse(response.content)
    except OutputParserException:
        raise OutputParserException("Context too big. Unable to parse jobs!")
    return res

if __name__ == "__main__":
    process_post("data/raw_posts.json","data/processed_posts.json")