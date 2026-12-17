from agents import build_reader_agent , build_search_agent , writer_chain ,critic_chain 

def run_research_pipeline(topic:str)->dict:
   state = {}
   #search agent working
   print("\n"+ "="*50)
   print("step 1: Search agent is working")
   print("="*50)
   search_agent  = build_search_agent()
   search_result = search_agent.invoke({
      "messages":[('user', f"find recent, reliable and detailed information about {topic}")]
    })
   state["search_results"] = search_result['messages'][-1].text
   print("\n search result", state['search_results'])

   #1st agent done through tavily

#calling the second agent which is build_reader_agent (beautiful soap)
#step 2
#reader_agent
   print("\n"+ "="*50)
   print("step 2: reader agent is scraping the top resources")
   print ("="*30)
   reader_agent = build_reader_agent()
   reader_result = reader_agent.invoke({
      'messages': [('user',
      f'based on the following search result about {topic}'','
      f'pick the most relevent url and scrape it for deeper content \n \n '
      f"search results: \n{state['search_results'][:800]}"
       )]
   })
   state['scraped_content'] = reader_result['messages'][-1].text
   print ("scraped content \n ", state['scraped_content'])
   #step 3 writer chain 
   print("\n" + "=" * 50)
   print("step 3:writer is drafting the report ")
   print( "=" * 50)
   research_combined  = (
      f"SEARCH RESULTS :\n{state['search_results']}\n\n"
      f'DETAILED SCRAPED CONTENT  : \n{state["scraped_content"]}'
    )
   state['report'] = writer_chain.invoke({
         'topic': topic,
         'research': research_combined  
    })
   print("\n final report\n",state['report'])
    #critic report 
   print("\n"+ "=" *50)
   print("step 4 critic is reviewing ")
   print( "="*50)
   state['feedback']= critic_chain.invoke({
         'report': state['report']
      })
   print("\n critic report \n", state['feedback'])
   return state
#to call pipeline
if __name__ == "__main__" :
      topic = input("\n enter a research topic")
      run_research_pipeline(topic)
